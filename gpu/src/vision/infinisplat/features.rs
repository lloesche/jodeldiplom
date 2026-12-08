//! InfiniSplat's image features and its Gaussian head, one network on the
//! device: DINOv3 ViT-L/16 over the picture (`dino`), a small residual
//! encoder of it at a quarter of its size (`basic`), and at each point the
//! two maps sampled, gated into one feature and taken through an MLP to
//! the point's 14 changes from its initial Gaussian (`head`).

use jodel_tensors::{DType, Tensors};

use super::super::net::Io;
use super::super::ops::{Grid, Img, Land, Plan, StatsScratch, RELU, SIGMOID};
use super::super::{vit, At, Named};
use super::{HEIGHT, WIDTH};

/// The tensor names' prefixes: the image branch's backbone's, its small
/// encoder's and the head's.
const BACKBONE: &str = "encoder.image_feature_branch.backbone.";
const BASIC: &str = "encoder.image_feature_branch.basic_encoder.";
const HEAD: &str = "encoder.implicit_gs_head.";
/// Names of our own in the packed weights: InstanceNorm's (no weights of
/// its own) ones and zeros, DINOv3's first tokens and its rotary table.
const ONES: &str = "infinisplat.ones";
const ZEROS: &str = "infinisplat.zeros";
const PREFIX_TOKENS: &str = "infinisplat.prefix";
const ROPE: &str = "infinisplat.rope";

/// DINOv3's width, heads, blocks, patch side, grid (rows, columns), its
/// first tokens (the class token and four storage tokens) and its tokens.
pub(super) const C: usize = 1024;
const HEADS: usize = 16;
const LAYERS: usize = 24;
const PATCH: usize = 16;
pub(super) const ROWS: usize = HEIGHT / PATCH;
pub(super) const COLUMNS: usize = WIDTH / PATCH;
pub(super) const PREFIX: usize = 5;
pub(super) const TOKENS: usize = PREFIX + ROWS * COLUMNS;
/// DINOv3's LayerNorms' epsilon.
const EPS: f32 = 1e-5;
/// The rotary angles' pairs per axis.
const PAIRS: usize = 16;

/// The small encoder's map's width and side (a quarter of the picture's),
/// its levels' widths and InstanceNorm's epsilon.
pub(super) const BASIC_DIM: usize = 128;
pub(super) const BASIC_H: usize = HEIGHT / 4;
pub(super) const BASIC_W: usize = WIDTH / 4;
const LEVELS: [usize; 4] = [64, 96, 128, 128];
const IN_EPS: f32 = 1e-5;

/// The head's MLP's widths after the fused feature, and its outputs (a
/// point's changes).
const HIDDEN: [usize; 3] = [1024, 256, 64];
pub const DELTAS: usize = 14;
/// The points the head takes at a time.
const CHUNK: usize = 22_464;

/// Where the parts of the network's input lie: the picture normalised as
/// DINOv3 takes it (ImageNet's mean and spread), the picture at -1..1 as
/// the small encoder takes it (both `HEIGHT × WIDTH × 3`), then the points
/// (y, x pairs).
pub(super) struct Input;

impl Input {
    pub(super) const DINO: usize = 0;
    pub(super) const BASIC: usize = HEIGHT * WIDTH * 3;
    pub(super) const POINTS: usize = 2 * HEIGHT * WIDTH * 3;
}

/// What a run gives back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    /// DINOv3's tokens after its last block, the patches' normed (6917 ×
    /// 1024: the class token, four storage tokens, then 72 × 96 patches).
    DinoTokens,
    /// The small encoder's map (288 × 384 × 128).
    Basic,
    /// Each point's changes from its initial Gaussian (14 a point).
    Deltas,
}

/// DINOv3's checkpoint as a DINOv2 block reads it: each block's qkv bias
/// times its mask (`attn.qkv.bias_mask`: the keys' bias off).
struct MaskedBias<'a>(&'a dyn Tensors);

impl Tensors for MaskedBias<'_> {
    fn raw(&self, name: &str) -> Result<(&DType, &[usize], &[u8]), String> {
        self.0.raw(name)
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let mut values = self.0.get(name, shape)?;
        if let Some(stem) = name.strip_suffix("attn.qkv.bias") {
            let mask = self.0.get(&format!("{stem}attn.qkv.bias_mask"), shape)?;
            for (v, m) in values.iter_mut().zip(mask) {
                *v *= m;
            }
        }
        Ok(values)
    }
}

/// DINOv3's rotary table from its `periods`: the rows' angles' cosines
/// and sines, then the columns' (16 pairs an entry); a patch's coordinate
/// its centre over the side, to -1..1.
fn rope_table(periods: &[f32]) -> Vec<f32> {
    let coordinate = |i: usize, n: usize| 2.0 * ((i as f64 + 0.5) / n as f64) - 1.0;
    let mut table = Vec::with_capacity((ROWS + COLUMNS) * PAIRS * 2);
    for (i, n) in (0..ROWS)
        .map(|i| (i, ROWS))
        .chain((0..COLUMNS).map(|i| (i, COLUMNS)))
    {
        for &period in periods {
            let angle = 2.0 * std::f64::consts::PI * coordinate(i, n) / f64::from(period);
            table.extend([angle.cos() as f32, angle.sin() as f32]);
        }
    }
    table
}

/// DINOv3's weights.
fn dino_weights(t: &dyn Tensors, w: &mut Named) -> Result<(), String> {
    let n = |s: &str| format!("{BACKBONE}{s}");
    let mut prefix = t.get(&n("cls_token"), &[1, 1, C])?;
    prefix.extend(t.get(&n("storage_tokens"), &[1, PREFIX - 1, C])?);
    w.put(PREFIX_TOKENS, &prefix);
    w.put(
        ROPE,
        &rope_table(&t.get(&n("rope_embed.periods"), &[PAIRS])?),
    );
    w.conv(t, &n("patch_embed.proj"), (3, C, PATCH), true)?;
    let masked = MaskedBias(t);
    for l in 0..LAYERS {
        vit::block_weights(&masked, w, &n(&format!("blocks.{l}")), C)?;
    }
    w.vector(t, &n("norm.weight"), C)?;
    w.vector(t, &n("norm.bias"), C)
}

/// The small encoder's residual blocks: level `l`'s two, `(name, ins,
/// outs, stride)`.
fn blocks() -> Vec<(String, usize, usize, usize)> {
    let mut out = Vec::new();
    let mut ins = LEVELS[0];
    for (l, &dim) in LEVELS.iter().enumerate() {
        let stride = if l == 0 { 1 } else { 2 };
        out.push((format!("{BASIC}layer{}.0", l + 1), ins, dim, stride));
        out.push((format!("{BASIC}layer{}.1", l + 1), dim, dim, 1));
        ins = dim;
    }
    out
}

/// The small encoder's weights.
fn basic_weights(t: &dyn Tensors, w: &mut Named) -> Result<(), String> {
    w.conv(t, &format!("{BASIC}conv1"), (3, LEVELS[0], 7), true)?;
    for (name, ins, outs, stride) in blocks() {
        w.conv(t, &format!("{name}.conv1"), (ins, outs, 3), true)?;
        w.conv(t, &format!("{name}.conv2"), (outs, outs, 3), true)?;
        if stride != 1 {
            w.conv(t, &format!("{name}.downsample.0"), (ins, outs, 1), true)?;
        }
    }
    let cat: usize = LEVELS.iter().sum();
    w.conv(t, &format!("{BASIC}conv2"), (cat, 2 * BASIC_DIM, 3), true)?;
    w.conv(
        t,
        &format!("{BASIC}conv3"),
        (2 * BASIC_DIM, BASIC_DIM, 1),
        true,
    )?;
    let widest = 2 * BASIC_DIM;
    w.put(ONES, &vec![1.0; widest]);
    w.put(ZEROS, &vec![0.0; widest]);
    Ok(())
}

/// The head's weights: the small encoder's feature taken to DINOv3's
/// width, the gate, the MLP.
fn head_weights(t: &dyn Tensors, w: &mut Named) -> Result<(), String> {
    w.linear(t, &format!("{HEAD}gate_proj"), (BASIC_DIM, C), true, None)?;
    w.linear(t, &format!("{HEAD}gate.0"), (2 * C, C), true, None)?;
    let mut ins = C;
    for (i, outs) in HIDDEN.into_iter().chain([DELTAS]).enumerate() {
        w.linear(t, &mlp(i), (ins, outs), true, None)?;
        ins = outs;
    }
    Ok(())
}

/// The MLP's layer `i`.
fn mlp(i: usize) -> String {
    format!("{HEAD}out_layer.layers.{}", 2 * i)
}

/// The network's weights.
pub(super) fn read(t: &dyn Tensors, w: &mut Named) -> Result<(), String> {
    dino_weights(t, w)?;
    basic_weights(t, w)?;
    head_weights(t, w)
}

/// ImageNet's mean and spread, DINOv3's input's normalisation (the image
/// branch's `_mean` and `_std`, constants of its code; the input is
/// normalised before it goes up).
pub(super) const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub(super) const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// The buffers the small encoder works in: four as large as its first
/// level's map (`big`), its three coarser levels' outputs, the levels side
/// by side at a quarter of the picture (`cat`), its output (`out`), a
/// buffer of zeros never written, and GroupNorm's scratch.
struct BasicWork {
    big: [usize; 4],
    levels: [usize; 3],
    cat: usize,
    out: usize,
    zeros: usize,
    norms: StatsScratch,
}

/// InstanceNorm (no weights of its own) of `x` into `out`, ReLU after it
/// if `relu`.
fn instance_norm(p: &mut Plan, w: &dyn At, (x, out): (Img, Img), relu: bool, norms: StatsScratch) {
    p.group_norm(
        (x, out),
        (w.at(ONES), w.at(ZEROS)),
        (x.c, IN_EPS),
        relu,
        norms,
    );
}

/// `x` (channels side by side) through ReLU in place: the larger of it and
/// the zeros in buffer `zeros`.
fn relu(p: &mut Plan, x: Img, zeros: usize) {
    assert_eq!(x.ld, x.c);
    p.copy_as(
        [1, 1, x.pixels(), x.c],
        (zeros, 0, [0, 0, 0]),
        (x.buf, x.off, [0, 0, x.c]),
        Land::Max,
    );
}

/// The residual block `name` (`outs` wide, its first convolution of
/// `stride`) on `x` into buffer `out`, in the buffers `tmp`.
fn residual(
    p: &mut Plan,
    w: &dyn At,
    (name, outs, stride): (&str, usize, usize),
    x: Img,
    (out, tmp): (usize, [usize; 2]),
    work: &BasicWork,
) -> Img {
    let (h, wd) = ((x.h - 1) / stride + 1, (x.w - 1) / stride + 1);
    let img = |buf: usize| Img::new(buf, 1, h, wd, outs);
    let (a, b, o) = (img(tmp[0]), img(tmp[1]), img(out));
    let conv = |s: &str, ins: usize, k: usize, st: usize| {
        w.cw(&format!("{name}.{s}"), (ins, outs, k), st, k / 2, true)
    };
    p.conv(x, &conv("conv1", x.c, 3, stride), a, 0);
    instance_norm(p, w, (a, b), true, work.norms);
    p.conv(b, &conv("conv2", outs, 3, 1), a, 0);
    instance_norm(p, w, (a, o), true, work.norms);
    if stride == 1 {
        p.copy_img(x, o, true);
    } else {
        p.conv(x, &conv("downsample.0", x.c, 1, stride), a, 0);
        instance_norm(p, w, (a, b), false, work.norms);
        p.copy_img(b, o, true);
    }
    relu(p, o, work.zeros);
    o
}

/// The small encoder on the picture `x` (-1..1, `HEIGHT × WIDTH × 3`) into
/// `work.out` (`BASIC_H × BASIC_W × BASIC_DIM`).
fn basic(p: &mut Plan, w: &dyn At, x: Img, work: &BasicWork) -> Img {
    let [b0, b1, b2, b3] = work.big;
    let (h, wd) = (x.h / 2, x.w / 2);
    let first = Img::new(b0, 1, h, wd, LEVELS[0]);
    let stem = w.cw(&format!("{BASIC}conv1"), (3, LEVELS[0], 7), 2, 3, true);
    p.conv(x, &stem, first, 0);
    let mut cur = Img::new(b1, 1, h, wd, LEVELS[0]);
    instance_norm(p, w, (first, cur), true, work.norms);
    // Each level's first block into b3, its second into the level's own
    // buffer (the first level's: b1, free again by then).
    let mut levels = Vec::new();
    let homes = [b1, work.levels[0], work.levels[1], work.levels[2]];
    for (i, (name, _, outs, stride)) in blocks().into_iter().enumerate() {
        let out = if i % 2 == 0 { b3 } else { homes[i / 2] };
        cur = residual(p, w, (&name, outs, stride), cur, (out, [b0, b2]), work);
        if i % 2 == 1 {
            levels.push(cur);
        }
    }
    // The levels at a quarter of the picture, side by side.
    let cat_c: usize = LEVELS.iter().sum();
    let mut at = 0;
    for level in &levels {
        let to = Img {
            off: at,
            ld: cat_c,
            ..Img::new(work.cat, 1, BASIC_H, BASIC_W, level.c)
        };
        p.resize(*level, to);
        at += level.c;
    }
    let cat = Img::new(work.cat, 1, BASIC_H, BASIC_W, cat_c);
    let mid = Img::new(b0, 1, BASIC_H, BASIC_W, 2 * BASIC_DIM);
    let conv2 = w.cw(
        &format!("{BASIC}conv2"),
        (cat_c, 2 * BASIC_DIM, 3),
        1,
        1,
        true,
    );
    p.conv(cat, &conv2, mid, 0);
    let normed = Img::new(b2, 1, BASIC_H, BASIC_W, 2 * BASIC_DIM);
    instance_norm(p, w, (mid, normed), true, work.norms);
    let out = Img::new(work.out, 1, BASIC_H, BASIC_W, BASIC_DIM);
    let conv3 = w.cw(
        &format!("{BASIC}conv3"),
        (2 * BASIC_DIM, BASIC_DIM, 1),
        1,
        0,
        true,
    );
    p.conv(normed, &conv3, out, 0);
    out
}

/// The buffers the head works in, `CHUNK` points at a time: the sampled
/// DINOv3 feature and the small encoder's (taken to DINOv3's width) side
/// by side (`pair`), the gate, the fused feature, and two for the MLP.
struct HeadWork {
    pair: usize,
    gate: usize,
    fused: usize,
    hidden: [usize; 2],
}

/// The head at the `n` points (in the input buffer `input` from
/// [`Input::POINTS`]) on DINOv3's map `dino` and the small encoder's
/// `basic`: each point's changes into `out` (a row a point).
fn head(
    p: &mut Plan,
    w: &dyn At,
    (dino, basic): (Img, Img),
    (input, n): (usize, usize),
    work: &HeadWork,
    out: usize,
) {
    let at = |s: &str| w.at(&format!("{HEAD}{s}"));
    let mut start = 0;
    while start < n {
        let q = CHUNK.min(n - start);
        let rows = |buf: usize, c: usize| Img::rows(buf, q, c);
        let pair = rows(work.pair, 2 * C);
        let d = Img { c: C, ..pair };
        let b = Img {
            off: C,
            c: C,
            ..pair
        };
        let points = (input, Input::POINTS + 2 * start, q);
        p.gather(dino, points, d);
        // The small encoder's feature lands in the fused buffer, free
        // until the blend.
        let sampled = rows(work.fused, BASIC_DIM);
        p.gather(basic, points, sampled);
        p.linear(
            sampled,
            at("gate_proj.weight"),
            Some(at("gate_proj.bias")),
            b,
            0,
        );
        let gate = rows(work.gate, C);
        p.linear(
            pair,
            at("gate.0.weight"),
            Some(at("gate.0.bias")),
            gate,
            SIGMOID,
        );
        let fused = rows(work.fused, C);
        p.blend((d, b), gate, fused);
        let mut x = fused;
        let widths = HIDDEN.into_iter().chain([DELTAS]);
        for (i, outs) in widths.enumerate() {
            let last = i == HIDDEN.len();
            let y = if last {
                Img {
                    off: start * DELTAS,
                    ..rows(out, DELTAS)
                }
            } else {
                rows(work.hidden[i % 2], outs)
            };
            let flags = if last { 0 } else { RELU };
            let name = mlp(i);
            let (wt, bias) = (
                w.at(&format!("{name}.weight")),
                w.at(&format!("{name}.bias")),
            );
            p.linear(x, wt, Some(bias), y, flags);
            x = y;
        }
        start += q;
    }
}

/// The f32s of the input for `n` points.
pub(super) fn input_len(n: usize) -> usize {
    Input::POINTS + 2 * n
}

/// The network's plan for `n` points, giving back what `reading` asks for.
pub(super) fn plan(w: &dyn At, reading: Reading, n: usize) -> (Plan, Io) {
    let mut p = Plan::new();
    let input = p.buffer(input_len(n));
    // DINOv3's buffers; all but its tokens (DINOv3's map, kept for the
    // head) grown to the small encoder's first level's map, and used for
    // it after.
    let big_len = (HEIGHT / 2) * (WIDTH / 2) * LEVELS[0];
    let b = vit::Buffers {
        x: p.buffer(TOKENS * C),
        xn: p.buffer(big_len.max(TOKENS * C)),
        qkv: p.buffer(big_len.max(TOKENS * 3 * C)),
        att: p.buffer(big_len.max(TOKENS * C)),
        up: p.buffer(big_len.max(TOKENS * 4 * C)),
        n: TOKENS,
        c: C,
        views: 1,
    };
    let n_at = |s: &str| w.at(&format!("{BACKBONE}{s}"));
    let patches = Img {
        off: PREFIX * C,
        ..Img::new(b.x, 1, ROWS, COLUMNS, C)
    };
    let embed = w.cw(
        &format!("{BACKBONE}patch_embed.proj"),
        (3, C, PATCH),
        PATCH,
        0,
        true,
    );
    let picture = Img {
        off: Input::DINO,
        ..Img::new(input, 1, HEIGHT, WIDTH, 3)
    };
    p.conv(picture, &embed, patches, 0);
    p.table(b.x, 0, PREFIX * C, w.at(PREFIX_TOKENS), PREFIX * C, false);
    let grid = Grid::Prefixed {
        prefix: PREFIX,
        rows: ROWS,
    };
    let rope = w.at(ROPE);
    for l in 0..LAYERS {
        let name = format!("{BACKBONE}blocks.{l}");
        vit::block(&mut p, w, &name, &b, (HEADS, EPS), |p| {
            p.rope(b.rows(b.qkv, 3 * C), HEADS, COLUMNS, grid, rope);
        });
    }
    let tokens = Img {
        off: PREFIX * C,
        ..Img::rows(b.x, ROWS * COLUMNS, C)
    };
    p.layernorm(tokens, tokens, n_at("norm.weight"), n_at("norm.bias"), EPS);
    let read = |output: usize, count: usize| Io {
        input,
        output,
        count,
    };
    if reading == Reading::DinoTokens {
        return (p, read(b.x, TOKENS * C));
    }

    let work = BasicWork {
        big: [b.xn, b.qkv, b.att, b.up],
        levels: [1, 2, 3]
            .map(|l| p.buffer(BASIC_H * BASIC_W * LEVELS[l] / 4usize.pow(l as u32 - 1))),
        cat: p.buffer(BASIC_H * BASIC_W * LEVELS.iter().sum::<usize>()),
        out: p.buffer(BASIC_H * BASIC_W * BASIC_DIM),
        zeros: p.buffer(2 * BASIC_DIM),
        norms: StatsScratch {
            parts: p.buffer(1),
            stats: p.buffer(1),
        },
    };
    let x = Img {
        off: Input::BASIC,
        ..Img::new(input, 1, HEIGHT, WIDTH, 3)
    };
    let basic_map = basic(&mut p, w, x, &work);
    if reading == Reading::Basic {
        return (p, read(work.out, BASIC_H * BASIC_W * BASIC_DIM));
    }

    let head_work = HeadWork {
        pair: work.cat,
        gate: work.big[0],
        fused: work.big[1],
        hidden: [work.big[2], work.big[3]],
    };
    assert!(CHUNK * 2 * C <= p.sizes[work.cat] && CHUNK * C <= big_len);
    let out = p.buffer(n * DELTAS);
    head(&mut p, w, (patches, basic_map), (input, n), &head_work, out);
    (p, read(out, n * DELTAS))
}
