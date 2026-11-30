//! FLUX.2's autoencoder (diffusers' `AutoencoderKLFlux2`, bf16): its
//! decoder for the picture (from the transformer's tokens, the latents'
//! 2 × 2 patches as its batch norm normalized them). Every convolution is a matrix multiply reading its
//! patches where they lie, its group norm and SiLU taken on the way (the
//! norm's statistics first, in two small dispatches); the middle block's
//! attention (one head of 512 over every latent pixel) as two matrix
//! multiplies around a softmax, a band of queries at a time.
//!
//! Its buffers are five large slots taken in turns (`Slots`): a resnet
//! block's input, its first convolution's output, and (where the channels
//! change) its shortcut's; the attention's queries, keys and values, the
//! values transposed, the scores and the output.

use super::bands::{self, Stage};
use super::plan::{At, Conv, Mat, Norm, Plan, Tail};
use super::weights::{Packing, Source};

pub(super) const GROUPS: usize = 32;
pub(super) const EPS: f32 = 1e-6;
const BN_EPS: f32 = 1e-4;
pub(crate) const LATENT: usize = 32;
/// The channels by block (the decoder's in reverse).
const BLOCKS: [usize; 4] = [128, 256, 512, 512];
const MID: usize = 512;
/// The attention's queries a band.
const BAND: usize = 2048;

/// A resnet block: two group norms with SiLU and 3 × 3 convolutions, and a
/// 1 × 1 shortcut where the channels change.
pub(super) struct Resnet {
    cin: usize,
    pub(super) cout: usize,
    pub(super) norm1: (usize, usize),
    pub(super) conv1: Mat,
    pub(super) norm2: (usize, usize),
    pub(super) conv2: Mat,
    pub(super) shortcut: Option<Mat>,
}

/// The middle block's attention: its group norm, queries, keys, values
/// and output (1 × 1 convolutions, with biases).
struct Attention {
    norm: (usize, usize),
    q: Mat,
    k: Mat,
    v: Mat,
    out: Mat,
}

struct Middle {
    first: Resnet,
    attention: Attention,
    second: Resnet,
}

struct Decoder {
    post_quant: Mat,
    conv_in: Mat,
    middle: Middle,
    /// Each block's resnets and its upsampling's convolution.
    blocks: Vec<(Vec<Resnet>, Option<Mat>)>,
    norm_out: (usize, usize),
    conv_out: Mat,
}

/// The autoencoder's weights in a part's buffers.
pub(crate) struct Vae {
    decoder: Decoder,
    /// The batch norm's means and spreads (√(var + ε)) over the latents'
    /// 128 patch channels.
    bn: (usize, usize),
}

/// The checkpoint (or its shapes alone) into a part's packing: a
/// convolution's weights (name, cin, cout, size), a linear layer's as a
/// 1 × 1 convolution, a vector's (name, length).
struct Weights<'p, 'a> {
    src: Source<'a>,
    pack: &'p mut Packing<'a>,
}

/// A convolution's input channels as the kernels read them (a multiple of
/// 4: the picture's 3 padded).
pub(super) fn padded(cin: usize) -> usize {
    cin.next_multiple_of(4)
}

impl Weights<'_, '_> {
    fn conv(
        &mut self,
        name: &str,
        (cin, cout, size): (usize, usize, usize),
    ) -> Result<Mat, String> {
        self.pack
            .conv(self.src, name, (cin, cout, size), padded(cin))
    }

    fn linear(&mut self, name: &str, (cin, cout): (usize, usize)) -> Result<Mat, String> {
        self.pack.linear(self.src, name, (cin, cout))
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<usize, String> {
        self.pack.bf16_vector(self.src, name, len)
    }

    fn values(&mut self, values: &[f32]) -> usize {
        self.pack.vector(values)
    }

    fn get(&mut self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        self.src.get(name, len)
    }
}

fn norm(s: &mut Weights, name: &str, c: usize) -> Result<(usize, usize), String> {
    Ok((
        s.vector(&format!("{name}.weight"), c)?,
        s.vector(&format!("{name}.bias"), c)?,
    ))
}

fn resnet(s: &mut Weights, name: &str, cin: usize, cout: usize) -> Result<Resnet, String> {
    Ok(Resnet {
        cin,
        cout,
        norm1: norm(s, &format!("{name}.norm1"), cin)?,
        conv1: s.conv(&format!("{name}.conv1"), (cin, cout, 3))?,
        norm2: norm(s, &format!("{name}.norm2"), cout)?,
        conv2: s.conv(&format!("{name}.conv2"), (cout, cout, 3))?,
        shortcut: if cin != cout {
            Some(s.conv(&format!("{name}.conv_shortcut"), (cin, cout, 1))?)
        } else {
            None
        },
    })
}

fn middle(s: &mut Weights, name: &str) -> Result<Middle, String> {
    let a = format!("{name}.attentions.0");
    Ok(Middle {
        first: resnet(s, &format!("{name}.resnets.0"), MID, MID)?,
        attention: Attention {
            norm: norm(s, &format!("{a}.group_norm"), MID)?,
            q: s.linear(&format!("{a}.to_q"), (MID, MID))?,
            k: s.linear(&format!("{a}.to_k"), (MID, MID))?,
            v: s.linear(&format!("{a}.to_v"), (MID, MID))?,
            out: s.linear(&format!("{a}.to_out.0"), (MID, MID))?,
        },
        second: resnet(s, &format!("{name}.resnets.1"), MID, MID)?,
    })
}

impl Vae {
    /// The weights from the checkpoint (or its shapes alone) into `pack`.
    pub(crate) fn pack<'a>(src: Source<'a>, pack: &mut Packing<'a>) -> Result<Vae, String> {
        Vae::from(&mut Weights { src, pack })
    }

    fn from(s: &mut Weights) -> Result<Vae, String> {
        let mut blocks = Vec::new();
        let mut cin = MID;
        for (i, &c) in BLOCKS.iter().rev().enumerate() {
            let b = format!("decoder.up_blocks.{i}");
            let resnets = (0..3)
                .map(|j| {
                    resnet(
                        s,
                        &format!("{b}.resnets.{j}"),
                        if j == 0 { cin } else { c },
                        c,
                    )
                })
                .collect::<Result<Vec<_>, String>>()?;
            let up = if i + 1 < BLOCKS.len() {
                Some(s.conv(&format!("{b}.upsamplers.0.conv"), (c, c, 3))?)
            } else {
                None
            };
            blocks.push((resnets, up));
            cin = c;
        }
        let decoder = Decoder {
            post_quant: s.conv("post_quant_conv", (LATENT, LATENT, 1))?,
            conv_in: s.conv("decoder.conv_in", (LATENT, MID, 3))?,
            middle: middle(s, "decoder.mid_block")?,
            blocks,
            norm_out: norm(s, "decoder.conv_norm_out", BLOCKS[0])?,
            conv_out: s.conv("decoder.conv_out", (BLOCKS[0], 3, 3))?,
        };
        let mean = s.get("bn.running_mean", 4 * LATENT)?;
        let spread: Vec<f32> = s
            .get("bn.running_var", 4 * LATENT)?
            .iter()
            .map(|v| (v + BN_EPS).sqrt())
            .collect();
        let bn = (s.values(&mean), s.values(&spread));
        Ok(Vae { decoder, bn })
    }
}

/// The autoencoder's slots: five large ones taken in turns, the group
/// norm's partial sums and statistics.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Slots {
    pub(crate) large: [u8; 5],
    pub(crate) part: u8,
    pub(crate) stats: u8,
}

/// A feature map: its slot, rows, columns and channels.
#[derive(Clone, Copy, Debug)]
pub(super) struct Map {
    pub(super) slot: u8,
    pub(super) h: usize,
    pub(super) w: usize,
    pub(super) c: usize,
}

impl Map {
    fn at(&self) -> At {
        At::new(self.slot, 0)
    }

    fn len(&self) -> usize {
        self.h * self.w * self.c
    }
}

/// How the decoder is planned: whole, each map held whole (the drawer's
/// room holds it); or in its least memory, its last two stages in bands of
/// rows (`bands.rs`) and the middle attention's scores a band of queries
/// as large as its slot holds, the maps in the slots the transformer
/// sized, the largest maps in the largest slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Fit {
    Whole,
    /// `rows`: each band that many rows tall, where given (for checks);
    /// else as tall as the slots hold.
    Bands {
        rows: Option<usize>,
    },
}

/// Plans the autoencoder's layers into `p`.
struct Planner<'p> {
    p: &'p mut Plan,
    s: Slots,
    fit: Fit,
}

impl Planner<'_> {
    /// A feature map in `slot` (the slot made large enough).
    fn map(&mut self, slot: u8, h: usize, w: usize, c: usize) -> Map {
        let m = Map { slot, h, w, c };
        self.p.need(slot, m.len());
        m
    }

    /// The group norm's statistics of `x` (to the stats slot from `at`).
    fn stats(&mut self, x: Map, at: usize) -> At {
        let stats = At::new(self.s.stats, at);
        self.p.need(self.s.stats, at + 2 * GROUPS);
        self.p.gn_stats(
            (x.h * x.w, x.c),
            x.at(),
            At::new(self.s.part, 0),
            stats,
            EPS,
        );
        stats
    }

    fn norm(&self, stats: At, (weight, bias): (usize, usize), c: usize, silu: bool) -> Norm {
        Norm {
            stats,
            weight,
            bias,
            group: c / GROUPS,
            silu,
        }
    }

    /// `w` over `x` into `out` (its slot made large enough).
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &mut self,
        x: Map,
        w: &Mat,
        (size, stride, pad, up): (usize, usize, (usize, usize), bool),
        out: u8,
        tail: Tail,
        norm: Option<Norm>,
    ) -> Map {
        let conv = Conv {
            input: x.at(),
            h: x.h,
            w: x.w,
            cin: padded(x.c),
            size,
            stride,
            pad: pad.0,
            trail: pad.1,
            up,
        };
        let (oh, ow) = conv.out();
        let y = self.map(out, oh, ow, w.n);
        self.p.conv(conv, w, y.at(), tail, norm);
        y
    }

    /// A resnet block on `x`, with `b` and (where the channels change) `c`
    /// free: the slot of its output.
    fn resnet(&mut self, r: &Resnet, x: Map, b: u8, c: u8) -> Map {
        assert_eq!(x.c, r.cin);
        let s1 = self.stats(x, 0);
        let n1 = self.norm(s1, r.norm1, r.cin, true);
        let h = self.conv(x, &r.conv1, (3, 1, (1, 1), false), b, Tail::Store, Some(n1));
        let s2 = self.stats(h, 2 * GROUPS);
        let n2 = self.norm(s2, r.norm2, r.cout, true);
        let out = match &r.shortcut {
            Some(sc) => self.conv(x, sc, (1, 1, (0, 0), false), c, Tail::Store, None),
            None => x,
        };
        self.conv(
            h,
            &r.conv2,
            (3, 1, (1, 1), false),
            out.slot,
            Tail::Add,
            Some(n2),
        );
        out
    }

    /// The middle block's attention on `x` (added to it), with four slots
    /// free.
    fn attention(&mut self, a: &Attention, x: Map, [qkv, vt, scores, out]: [u8; 4]) {
        let l = x.h * x.w;
        assert_eq!(l % 32, 0, "the attention's keys in rows of 32");
        let stats = self.stats(x, 0);
        let n = self.norm(stats, a.norm, x.c, false);
        let cv = |planner: &mut Planner, w: &Mat, at: usize| {
            let conv = Conv {
                input: x.at(),
                h: x.h,
                w: x.w,
                cin: x.c,
                size: 1,
                stride: 1,
                pad: 0,
                trail: 0,
                up: false,
            };
            planner.p.need(qkv, at + l * MID);
            planner
                .p
                .conv(conv, w, At::new(qkv, at), Tail::Store, Some(n));
        };
        cv(self, &a.q, 0);
        cv(self, &a.k, l * MID);
        cv(self, &a.v, 2 * l * MID);
        self.p.need(vt, MID * l);
        self.p.transpose(
            (l, MID),
            (At::new(qkv, 2 * l * MID), MID),
            (At::new(vt, 0), l),
        );
        let keys = Mat::of_slot(At::new(qkv, l * MID), l, MID, MID);
        let values = Mat::of_slot(At::new(vt, 0), MID, l, l);
        self.p.need(out, l * MID);
        // In its least memory, as many queries a band as the scores' slot
        // holds, in whole tiles of 128 rows (each row's values its own).
        let band = match self.fit {
            Fit::Whole => BAND,
            Fit::Bands { .. } => {
                (self.p.slots[usize::from(scores)] / l / 128 * 128).clamp(128, BAND)
            }
        };
        for r0 in (0..l).step_by(band) {
            let rows = band.min(l - r0);
            self.p.need(scores, rows * l);
            let s = At::new(scores, 0);
            self.p.gemm(
                (At::new(qkv, r0 * MID), MID),
                rows,
                &keys,
                (s, l),
                Tail::Store,
            );
            self.p.softmax(rows, l, (s, l), 1.0 / (MID as f32).sqrt());
            self.p.gemm(
                (s, l),
                rows,
                &values,
                (At::new(out, r0 * MID), MID),
                Tail::Store,
            );
        }
        self.p
            .gemm((At::new(out, 0), MID), l, &a.out, (x.at(), MID), Tail::Add);
    }

    fn middle(&mut self, m: &Middle, x: Map, free: [u8; 4]) {
        self.resnet(&m.first, x, free[0], free[1]);
        self.attention(&m.attention, x, free);
        self.resnet(&m.second, x, free[0], free[1]);
    }
}

impl Vae {
    /// The decoder over `h/16 × w/16` latent tokens at `tokens`: the
    /// picture (`h × w × 3`, in -1..1) to `image`, planned as `fit` says.
    pub(crate) fn plan_decode(
        &self,
        p: &mut Plan,
        s: Slots,
        tokens: At,
        (h, w): (usize, usize),
        image: At,
        fit: Fit,
    ) {
        let d = &self.decoder;
        let mut s = s;
        if let Fit::Bands { .. } = fit {
            // In its least memory the slots are taken as the transformer
            // sized them, the largest first: `a` and `b` hold the first two
            // blocks' maps and the bands' input (126 MiB at 1344 × 768),
            // the others the middle attention's parts and the bands.
            s.large
                .sort_by_key(|&l| std::cmp::Reverse(p.slots[usize::from(l)]));
        }
        let [a, b, c, e, f] = s.large;
        let mut pl = Planner { p, s, fit };
        let lat = pl.map(e, h / 8, w / 8, LATENT);
        pl.p.unpatchify((h / 16, w / 16), tokens, lat.at(), self.bn);
        let post = pl.conv(
            lat,
            &d.post_quant,
            (1, 1, (0, 0), false),
            f,
            Tail::Store,
            None,
        );
        let mut x = pl.conv(
            post,
            &d.conv_in,
            (3, 1, (1, 1), false),
            a,
            Tail::Store,
            None,
        );
        pl.middle(&d.middle, x, [b, c, e, f]);
        // The blocks: x moves between `a`, `b` and `c`.
        for (i, (resnets, up)) in d.blocks.iter().enumerate() {
            for r in resnets {
                let others: Vec<u8> = [a, b, c].into_iter().filter(|&s| s != x.slot).collect();
                x = pl.resnet(r, x, others[0], others[1]);
            }
            if let (Fit::Bands { rows }, true) = (fit, i + 3 == d.blocks.len()) {
                // The last two stages (this block's upsampling and the
                // next block's resnets, then the last's with the output's
                // convolution) in bands: the first's output whole in the
                // largest slot free, the second's the picture.
                self.plan_bands(pl.p, s, x, image, rows);
                return;
            }
            if let Some(u) = up {
                let to = [a, b, c]
                    .into_iter()
                    .find(|&s| s != x.slot)
                    .expect("three slots");
                x = pl.conv(x, u, (3, 1, (1, 1), true), to, Tail::Store, None);
            }
        }
        let stats = pl.stats(x, 0);
        let n = pl.norm(stats, d.norm_out, x.c, true);
        assert_eq!(image.off, 0);
        pl.conv(
            x,
            &d.conv_out,
            (3, 1, (1, 1), false),
            image.slot,
            Tail::Store,
            Some(n),
        );
    }

    /// The last two stages of the decoder in bands (`bands.rs`), from `x`
    /// (the output of the third block from the end's resnets) to the
    /// picture at `image`; the first stage's output whole in the largest
    /// of the large slots but `x`'s.
    fn plan_bands(&self, p: &mut Plan, s: Slots, x: Map, image: At, rows: Option<usize>) {
        let d = &self.decoder;
        let n = d.blocks.len();
        let up = |i: usize| d.blocks[i].1.as_ref().expect("an upsampling");
        let first = Stage::new(up(n - 3), x.c, &d.blocks[n - 2].0, None);
        let free = |taken: u8| -> Vec<u8> { s.large.into_iter().filter(|&l| l != taken).collect() };
        let others = free(x.slot);
        let out = (others.iter().copied())
            .max_by_key(|&l| (p.slots[usize::from(l)], std::cmp::Reverse(l)))
            .expect("large slots");
        let y = Map {
            slot: out,
            h: 2 * x.h,
            w: 2 * x.w,
            c: first.out_channels(),
        };
        bands::plan_stage(p, s, &first, (x, At::new(out, 0)), &others, rows);
        let second = Stage::new(
            up(n - 2),
            y.c,
            &d.blocks[n - 1].0,
            Some((d.norm_out, &d.conv_out)),
        );
        bands::plan_stage(p, s, &second, (y, image), &free(y.slot), rows);
    }
}
