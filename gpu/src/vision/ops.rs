//! A network's plan: its buffers and its dispatches, each written by a
//! helper that knows its kernel's numbers (`conv.wgsl`, `ops.wgsl`,
//! `attention.wgsl`).

use super::Kernel;
use crate::engine::{self, params, spread};

/// One dispatch: its kernel, its buffers (the plan's: src, src2, dst), its
/// numbers and its workgroups.
pub(crate) type Op = engine::Op<Kernel, [usize; 3], 24>;

/// An image (or rows of tokens) in a buffer: `views` of `h × w` pixels,
/// each pixel's `c` channels from `off`, pixels `ld` apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Img {
    pub(crate) buf: usize,
    pub(crate) off: usize,
    pub(crate) views: usize,
    pub(crate) h: usize,
    pub(crate) w: usize,
    pub(crate) c: usize,
    pub(crate) ld: usize,
}

impl Img {
    /// At the start of `buf`, its channels side by side.
    pub(crate) fn new(buf: usize, views: usize, h: usize, w: usize, c: usize) -> Img {
        Img {
            buf,
            off: 0,
            views,
            h,
            w,
            c,
            ld: c,
        }
    }

    /// Rows of tokens: `rows` of `c` features.
    pub(crate) fn rows(buf: usize, rows: usize, c: usize) -> Img {
        Img::new(buf, 1, 1, rows, c)
    }

    /// The pixels of all views.
    pub(crate) fn pixels(&self) -> usize {
        self.views * self.h * self.w
    }

    /// Rows `from..from + count` of it taken as one view of `pixels × 1`
    /// rows (tokens).
    pub(crate) fn tokens(self, from: usize, count: usize) -> Img {
        Img {
            off: self.off + from * self.ld,
            views: 1,
            h: 1,
            w: count,
            ..self
        }
    }

    /// The same values seen as `views × h × w`.
    pub(crate) fn shaped(self, views: usize, h: usize, w: usize) -> Img {
        assert_eq!(views * h * w, self.pixels());
        Img {
            views,
            h,
            w,
            ..self
        }
    }
}

/// A convolution's weights in the packed buffer: `cout × cin × k × k` as
/// `conv` reads them, a bias maybe; its stride and padding; `up > 1` for a
/// transposed convolution with its stride as its size (`cout` its outputs).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConvW {
    pub(crate) at: usize,
    pub(crate) bias: Option<usize>,
    pub(crate) cin: usize,
    pub(crate) cout: usize,
    pub(crate) k: usize,
    pub(crate) stride: usize,
    pub(crate) pad: usize,
    pub(crate) up: usize,
}

/// What a convolution does on the way in and out.
pub(crate) const ADD: u32 = 2;
pub(crate) const RELU_IN: u32 = 4;
pub(crate) const GELU: u32 = 8;
pub(crate) const RELU: u32 = 16;
/// The padding reflects the edge (a padding of one only).
pub(crate) const REFLECT: u32 = 32;
pub(crate) const ELU: u32 = 64;
/// The logistic function on the output.
pub(crate) const SIGMOID: u32 = 128;

/// What a statistic over an image gathers (`stats.wgsl`'s `GATHER_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gather {
    /// The sum (the mean, once finished).
    Sum = 0,
    /// The squares about the mean (one over the spread, once finished).
    Squares = 1,
    /// The largest.
    Largest = 2,
}

/// Where a statistic is worked out: `count` parts into buffer `parts`,
/// then the result into buffer `stats` from `at`.
#[derive(Clone, Copy, Debug)]
struct StatsAt {
    parts: usize,
    count: usize,
    stats: usize,
    at: usize,
}

/// The buffers statistics over images are worked out in: their parts (any
/// buffer, grown as needed) and their results (two values a group).
#[derive(Clone, Copy, Debug)]
pub(crate) struct StatsScratch {
    pub(crate) parts: usize,
    pub(crate) stats: usize,
}

/// How a disparity is held on its way to an inverse depth
/// ([`Plan::inverse_depth`]): to `low..high` before it is divided into
/// the disparity factor; the depths scaled by one over the nearest plus
/// `nearest_eps`, then held to `farthest`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DepthLimits {
    pub(crate) low: f32,
    pub(crate) high: f32,
    pub(crate) nearest_eps: f32,
    pub(crate) farthest: f32,
}

/// How a copy lands ([`Plan::copy_as`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Land {
    Set,
    Add,
    /// The larger of what is there and what comes.
    Max,
}

/// Where a token's 2-D rotary position comes from ([`Plan::rope`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Grid {
    /// A class token first at (0, 0), each patch at its row and column
    /// plus one, a head's first half turned by the row (DINOv2's).
    AfterClass,
    /// A class token first at (0, 0), every patch at (1, 1).
    Flat,
    /// `prefix` tokens first, not turned, then a grid of `rows` rows of
    /// patches, a head's halves paired value by value, the first 16 pairs
    /// turned by the row (DINOv3's): the table holds the rows' angles,
    /// then the columns'.
    Prefixed { prefix: usize, rows: usize },
}

/// An attention's operands (see `attention.wgsl`).
pub(crate) struct Attend {
    pub(crate) q: Img,
    pub(crate) k: Img,
    pub(crate) v: Img,
    pub(crate) out: Img,
    /// Queries and keys.
    pub(crate) nq: usize,
    pub(crate) nk: usize,
    pub(crate) heads: usize,
    pub(crate) d: usize,
    /// What the scores are scaled by (most networks: 1/√d).
    pub(crate) scale: f32,
}

/// A network's buffers and dispatches.
pub(crate) struct Plan {
    /// Each buffer's length in f32s; buffer 0 is a spare one for bindings
    /// a kernel does not read.
    pub(crate) sizes: Vec<usize>,
    pub(crate) ops: Vec<Op>,
    /// Scratch for attention's scores.
    scores: Option<usize>,
}

const SPARE: usize = 0;

impl Plan {
    pub(crate) fn new() -> Plan {
        Plan {
            sizes: vec![4],
            ops: Vec::new(),
            scores: None,
        }
    }

    /// A new buffer of `len` f32s.
    pub(crate) fn buffer(&mut self, len: usize) -> usize {
        self.sizes.push(len.max(1));
        self.sizes.len() - 1
    }

    /// Makes buffer `buf` at least `len` long.
    fn grow(&mut self, buf: usize, len: usize) {
        self.sizes[buf] = self.sizes[buf].max(len);
    }

    fn push(
        &mut self,
        kernel: Kernel,
        src: usize,
        src2: usize,
        dst: usize,
        p: [usize; 24],
        groups: [u32; 3],
    ) {
        assert!(
            src != dst && src2 != dst,
            "{kernel:?} reads the buffer it writes"
        );
        self.ops.push(Op {
            kernel,
            buffers: [src, src2, dst],
            params: p,
            groups,
            cost: crate::pace::Cost::UNESTIMATED,
        });
    }

    /// `out` (+)= the convolution of `x` by `w` (`flags`: [`ADD`],
    /// [`RELU_IN`], [`GELU`], [`RELU`]). `out`'s size is what the
    /// convolution makes.
    pub(crate) fn conv(&mut self, x: Img, w: &ConvW, out: Img, flags: u32) {
        let (in_h, in_w) = (x.h, x.w);
        assert_eq!(x.c, w.cin, "the input's channels");
        assert!(
            flags & REFLECT == 0 || w.pad <= 1,
            "a reflected padding of one at most"
        );
        let (out_h, out_w) = if w.up > 1 {
            assert_eq!((out.h, out.w), (in_h * w.up, in_w * w.up));
            (in_h, in_w)
        } else {
            let oh = (in_h + 2 * w.pad - w.k) / w.stride + 1;
            let ow = (in_w + 2 * w.pad - w.k) / w.stride + 1;
            assert_eq!((out.h, out.w), (oh, ow), "the output's size");
            (oh, ow)
        };
        assert_eq!(out.c, w.cout, "the output's channels");
        assert_eq!(out.views, x.views);
        let n = w.cout * w.up * w.up;
        let rows = x.views * out_h * out_w;
        let mut f = flags;
        if w.bias.is_some() {
            f |= 1;
        }
        let p = params(&[
            rows,
            n,
            w.k * w.k * w.cin,
            x.off,
            w.at,
            w.bias.unwrap_or(0),
            out.off,
            out.ld,
            f as usize,
            w.cin,
            x.ld,
            in_w,
            in_h,
            out_w,
            out_h,
            w.k | (w.stride << 8) | (w.pad << 16) | (w.up << 24),
        ]);
        assert!(rows.div_ceil(64) <= 65_535, "{rows} rows");
        self.push(
            Kernel::Conv,
            x.buf,
            SPARE,
            out.buf,
            p,
            [n.div_ceil(64) as u32, rows.div_ceil(64) as u32, 1],
        );
    }

    /// `out` (+)= `x`'s rows through a linear layer (`[in][out]` at `w`).
    pub(crate) fn linear(&mut self, x: Img, w: usize, bias: Option<usize>, out: Img, flags: u32) {
        let rows = x.pixels();
        let cw = ConvW {
            at: w,
            bias,
            cin: x.c,
            cout: out.c,
            k: 1,
            stride: 1,
            pad: 0,
            up: 1,
        };
        assert_eq!(rows, out.pixels());
        let x = Img {
            views: 1,
            h: 1,
            w: rows,
            ..x
        };
        let out = Img {
            views: 1,
            h: 1,
            w: rows,
            ..out
        };
        self.conv(x, &cw, out, flags);
    }

    /// LayerNorm of each pixel's channels of `x` into `out` (which may be
    /// `x`: in place), by the weights at `w` and `b`.
    pub(crate) fn layernorm(&mut self, x: Img, out: Img, w: usize, b: usize, eps: f32) {
        assert_eq!(x.pixels(), out.pixels());
        assert_eq!(x.c, out.c);
        self.layernorm_rows(
            (x.buf, x.off, x.ld, 0, 1),
            (out.buf, out.off, out.ld, 0),
            x.pixels(),
            x.c,
            (w, b, eps),
        );
    }

    /// LayerNorm of `rows` rows of `dim` values: row r at off + (r / per)·
    /// outer + (r % per)·inner in each of `from` (buf, off, outer, inner,
    /// per) and `to` (buf, off, outer, inner); the same buffer: in place.
    pub(crate) fn layernorm_rows(
        &mut self,
        from: (usize, usize, usize, usize, usize),
        to: (usize, usize, usize, usize),
        rows: usize,
        dim: usize,
        (w, b, eps): (usize, usize, f32),
    ) {
        self.norm_rows(from, to, (rows, dim), (w, b, eps));
    }

    /// `rows` rows of `dim` values normed (`layernorm`'s numbers in
    /// `ops.wgsl`), by the weights at `w` and `b`.
    fn norm_rows(
        &mut self,
        from: (usize, usize, usize, usize, usize),
        to: (usize, usize, usize, usize),
        (rows, dim): (usize, usize),
        (w, b, eps): (usize, usize, f32),
    ) {
        let in_place = from.0 == to.0;
        let flags = usize::from(in_place);
        let p = params(&[
            rows,
            dim,
            from.1,
            from.2,
            from.3,
            from.4,
            to.1,
            to.2,
            to.3,
            w,
            b,
            eps.to_bits() as usize,
            flags,
        ]);
        let x = rows.clamp(1, 65_535);
        let src = if in_place { SPARE } else { from.0 };
        self.push(
            Kernel::LayerNorm,
            src,
            SPARE,
            to.0,
            p,
            [x as u32, rows.div_ceil(x) as u32, 1],
        );
    }

    /// `out` = `x` resized to `out`'s size, bilinear with the corners
    /// aligned.
    pub(crate) fn resize(&mut self, x: Img, out: Img) {
        assert_eq!((x.views, x.c), (out.views, out.c));
        let p = params(&[
            x.views, x.c, x.h, x.w, out.h, out.w, x.off, out.off, x.ld, out.ld,
        ]);
        self.push(
            Kernel::Resize,
            x.buf,
            SPARE,
            out.buf,
            p,
            spread(out.pixels() * out.c),
        );
    }

    /// A strided copy (see `copy` in `ops.wgsl`): counts `n`, the source
    /// (buffer, offset, three strides), the destination likewise; added if
    /// `add`.
    pub(crate) fn copy(
        &mut self,
        n: [usize; 4],
        from: (usize, usize, [usize; 3]),
        to: (usize, usize, [usize; 3]),
        add: bool,
    ) {
        let land = if add { Land::Add } else { Land::Set };
        self.copy_as(n, from, to, land);
    }

    /// A strided copy as [`Plan::copy`], landing as `land` says.
    pub(crate) fn copy_as(
        &mut self,
        n: [usize; 4],
        from: (usize, usize, [usize; 3]),
        to: (usize, usize, [usize; 3]),
        land: Land,
    ) {
        let mode = match land {
            Land::Set => 0,
            Land::Add => 1,
            Land::Max => 2,
        };
        let p = params(&[
            n[0], n[1], n[2], n[3], from.1, from.2[0], from.2[1], from.2[2], to.1, to.2[0],
            to.2[1], to.2[2], mode,
        ]);
        self.push(
            Kernel::Copy,
            from.0,
            SPARE,
            to.0,
            p,
            spread(n.iter().product()),
        );
    }

    /// `out` (+)= `x`, image to image (the same shape).
    pub(crate) fn copy_img(&mut self, x: Img, out: Img, add: bool) {
        let land = if add { Land::Add } else { Land::Set };
        self.land_img(x, out, land);
    }

    /// `x` onto `out` (the same shape) as `land` says.
    pub(crate) fn land_img(&mut self, x: Img, out: Img, land: Land) {
        assert_eq!((x.pixels(), x.c), (out.pixels(), out.c));
        self.copy_as(
            [1, 1, x.pixels(), x.c],
            (x.buf, x.off, [0, 0, x.ld]),
            (out.buf, out.off, [0, 0, out.ld]),
            land,
        );
    }

    /// `out` = `x` (its channels side by side) through a depthwise `k × k`
    /// convolution (weights `[(ky·k + kx)][c]` at `w`, its bias at `b`),
    /// zero padded to keep its size.
    pub(crate) fn dwconv(&mut self, x: Img, (w, b, k): (usize, usize, usize), out: Img) {
        assert_eq!((x.ld, out.ld), (x.c, out.c), "channels side by side");
        assert_eq!((x.views, x.h, x.w, x.c), (out.views, out.h, out.w, out.c));
        let p = params(&[x.views, x.c, x.h, x.w, k, x.off, w, b, out.off]);
        self.push(
            Kernel::DwConv,
            x.buf,
            SPARE,
            out.buf,
            p,
            spread(x.pixels() * x.c),
        );
    }

    /// `out` = the largest of each 3 × 3 of `x`, stride 2, padding 1.
    pub(crate) fn maxpool(&mut self, x: Img, out: Img) {
        assert_eq!((x.views, x.c), (out.views, out.c));
        assert_eq!((out.h, out.w), ((x.h - 1) / 2 + 1, (x.w - 1) / 2 + 1));
        let p = params(&[
            x.views, x.c, x.h, x.w, out.h, out.w, x.off, out.off, x.ld, out.ld,
        ]);
        self.push(
            Kernel::MaxPool,
            x.buf,
            SPARE,
            out.buf,
            p,
            spread(out.pixels() * out.c),
        );
    }

    /// What `gather` gathers of each of `groups` groups of `x`'s channels:
    /// its parts into `at.parts` (`groups × at.count` f32s), then gathered
    /// into `at.stats` from `at.at` (see `stats.wgsl`; `eps` for
    /// [`Gather::Squares`]).
    fn group_stats(&mut self, x: Img, groups: usize, gather: Gather, at: StatsAt, eps: f32) {
        let pixels = x.pixels();
        let per = pixels.div_ceil(at.count);
        self.grow(at.parts, groups * at.count);
        let p = params(&[
            pixels,
            x.c,
            x.c / groups,
            at.count,
            per,
            x.off,
            x.ld,
            at.at,
            0,
            gather as usize,
        ]);
        self.push(
            Kernel::Stats,
            x.buf,
            at.stats,
            at.parts,
            p,
            [at.count as u32, groups as u32, 1],
        );
        let values = pixels * (x.c / groups);
        let p = params(&[
            at.count,
            values,
            0,
            at.at,
            gather as usize,
            eps.to_bits() as usize,
        ]);
        self.push(
            Kernel::Finish,
            at.parts,
            SPARE,
            at.stats,
            p,
            [groups as u32, 1, 1],
        );
    }

    /// The parts a statistic over `pixels` is gathered in: about a
    /// thousand pixels each, at most 256.
    fn parts(pixels: usize) -> usize {
        pixels.div_ceil(1024).clamp(1, 256)
    }

    /// `out` = `x` through GroupNorm of `groups` groups (eps `eps`, its
    /// weights at `w` and `b`), ReLU after it if `relu`; its statistics
    /// worked out in `scratch`.
    pub(crate) fn group_norm(
        &mut self,
        (x, out): (Img, Img),
        (w, b): (usize, usize),
        (groups, eps): (usize, f32),
        relu: bool,
        scratch: StatsScratch,
    ) {
        assert_eq!((x.pixels(), x.c), (out.pixels(), out.c));
        assert_eq!(x.c % groups, 0, "channels the groups share");
        self.grow(scratch.stats, 2 * groups);
        let at = StatsAt {
            parts: scratch.parts,
            count: Plan::parts(x.pixels()),
            stats: scratch.stats,
            at: 0,
        };
        self.group_stats(x, groups, Gather::Sum, at, eps);
        self.group_stats(x, groups, Gather::Squares, at, eps);
        let p = params(&[
            x.pixels(),
            x.c,
            x.c / groups,
            x.off,
            x.ld,
            0,
            w,
            b,
            out.off,
            out.ld,
            usize::from(relu),
        ]);
        self.push(
            Kernel::GroupNorm,
            x.buf,
            scratch.stats,
            out.buf,
            p,
            spread(x.pixels() * x.c),
        );
    }

    /// The largest of all of `x`'s values into `scratch.stats` at `at`.
    pub(crate) fn largest(&mut self, x: Img, scratch: StatsScratch, at: usize) {
        self.grow(scratch.stats, at + 1);
        let at = StatsAt {
            parts: scratch.parts,
            count: Plan::parts(x.pixels()),
            stats: scratch.stats,
            at,
        };
        self.group_stats(x, 1, Gather::Largest, at, 0.0);
    }

    /// SHARP's inverse depths of the disparity `d` (channels side by side)
    /// into `out` (`stats.wgsl`'s `inverse_depth`), held as `limits` says,
    /// by the statistics at `stats` (buffer, offset: the largest
    /// disparity, then the disparity factor).
    pub(crate) fn inverse_depth(
        &mut self,
        d: Img,
        limits: DepthLimits,
        stats: (usize, usize),
        out: Img,
    ) {
        assert_eq!((d.pixels(), d.c), (out.pixels(), out.c));
        assert_eq!((d.off, d.ld), (0, d.c), "the disparity whole");
        let count = d.pixels() * d.c;
        let bits = |v: f32| v.to_bits() as usize;
        let p = params(&[
            count,
            out.off,
            out.ld,
            stats.1,
            d.c,
            bits(limits.low),
            bits(limits.high),
            bits(limits.nearest_eps),
            bits(limits.farthest),
        ]);
        self.push(
            Kernel::InverseDepth,
            d.buf,
            stats.0,
            out.buf,
            p,
            spread(count),
        );
    }

    /// 2-D rotary positions on the queries and keys (heads of 64) of the
    /// qkv rows `qkv` (`tokens` of 3·C, C = 64·heads), from the table at
    /// `table`, a grid `cols` wide, each token placed as `grid` says.
    pub(crate) fn rope(&mut self, qkv: Img, heads: usize, cols: usize, grid: Grid, table: usize) {
        assert_eq!(qkv.off, 0);
        let tokens = qkv.pixels();
        let (mode, prefix, rows) = match grid {
            Grid::AfterClass => (0, 0, 0),
            Grid::Flat => (1, 0, 0),
            Grid::Prefixed { prefix, rows } => (2, prefix, rows),
        };
        let p = params(&[
            tokens,
            heads,
            qkv.ld,
            cols,
            heads * 64,
            mode,
            table,
            prefix,
            rows,
        ]);
        self.push(
            Kernel::Rope,
            SPARE,
            SPARE,
            qkv.buf,
            p,
            spread(tokens * heads * 64),
        );
    }

    /// `out` (a row a point) = the map `x` (one view) sampled bilinearly
    /// at the points (`n` of them: y, x in -1..1) in buffer `points` from
    /// `at`, zeros past its edge (`ops.wgsl`'s `gather`).
    pub(crate) fn gather(&mut self, x: Img, (points, at, n): (usize, usize, usize), out: Img) {
        assert_eq!(x.views, 1);
        assert_eq!((out.pixels(), out.c), (n, x.c));
        let p = params(&[n, x.c, x.h, x.w, x.off, x.ld, at, out.off, out.ld]);
        self.push(Kernel::Gather, x.buf, points, out.buf, p, spread(n * x.c));
    }

    /// `out` = `g`·`a` + (1 - `g`)·`b`, row by row (`ops.wgsl`'s `blend`):
    /// `a` and `b` in one buffer, `g` and `out` with their channels side
    /// by side.
    pub(crate) fn blend(&mut self, (a, b): (Img, Img), g: Img, out: Img) {
        let rows = a.pixels();
        assert_eq!((a.buf, a.ld), (b.buf, b.ld), "a and b side by side");
        assert!(b.off >= a.off);
        assert_eq!((g.ld, out.ld), (g.c, out.c), "channels side by side");
        assert!([b, g, out].iter().all(|i| (i.pixels(), i.c) == (rows, a.c)));
        let p = params(&[rows, a.c, a.off, a.ld, g.off, b.off - a.off, out.off]);
        self.push(Kernel::Blend, a.buf, g.buf, out.buf, p, spread(rows * a.c));
    }

    /// `count` values of the table at `table` into `buf` from `off`
    /// (repeating every `period`), set or added.
    pub(crate) fn table(
        &mut self,
        buf: usize,
        off: usize,
        count: usize,
        table: usize,
        period: usize,
        add: bool,
    ) {
        let p = params(&[count, off, table, usize::from(add), period]);
        self.push(Kernel::Table, SPARE, SPARE, buf, p, spread(count));
    }

    /// A batched matrix multiply (see `bmm` in `attention.wgsl`): one batch
    /// a head; A (src) and B (src2) and C (dst) each a buffer, an offset and
    /// their strides.
    fn bmm(
        &mut self,
        (m, n, k): (usize, usize, usize),
        heads: usize,
        a: (usize, usize, [usize; 2]),
        b: (usize, usize, [usize; 3]),
        c: (usize, usize, [usize; 2]),
        scale: f32,
    ) {
        let p = params(&[
            m,
            n,
            k,
            a.1,
            a.2[0],
            a.2[1],
            b.1,
            b.2[0],
            b.2[1],
            b.2[2],
            c.1,
            c.2[0],
            c.2[1],
            scale.to_bits() as usize,
        ]);
        assert!(heads <= 65_535 && m.div_ceil(64) <= 65_535);
        self.push(
            Kernel::Bmm,
            a.0,
            b.0,
            c.0,
            p,
            [n.div_ceil(64) as u32, m.div_ceil(64) as u32, heads as u32],
        );
    }

    /// Attention (see [`Attend`]): the scores of a chunk of queries at a
    /// time, at most [`SCORES`] of them.
    pub(crate) fn attend(&mut self, a: &Attend) {
        /// The most scores held at once.
        const SCORES: usize = 1 << 24;
        let query_chunk = if a.heads * a.nq * a.nk <= SCORES {
            a.nq
        } else {
            (SCORES / (a.heads * a.nk)).max(64) / 64 * 64
        };
        let len = a.heads * query_chunk.min(a.nq) * a.nk;
        let scores = match self.scores {
            Some(buf) => buf,
            None => {
                let buf = self.buffer(len);
                self.scores = Some(buf);
                buf
            }
        };
        self.grow(scores, len);
        let mut q0 = 0;
        while q0 < a.nq {
            let qs = query_chunk.min(a.nq - q0);
            let s_strides = [qs * a.nk, a.nk];
            // Scores: q · kᵀ · scale.
            self.bmm(
                (qs, a.nk, a.d),
                a.heads,
                (a.q.buf, a.q.off + q0 * a.q.ld, [a.d, a.q.ld]),
                (a.k.buf, a.k.off, [a.d, 1, a.k.ld]),
                (scores, 0, s_strides),
                a.scale,
            );
            let rows = a.heads * qs;
            let x = rows.clamp(1, 65_535);
            self.push(
                Kernel::Softmax,
                SPARE,
                SPARE,
                scores,
                params(&[rows, a.nk, 0]),
                [x as u32, rows.div_ceil(x) as u32, 1],
            );
            // Out: scores · v.
            self.bmm(
                (qs, a.d, a.nk),
                a.heads,
                (scores, 0, s_strides),
                (a.v.buf, a.v.off, [a.d, a.v.ld, 1]),
                (a.out.buf, a.out.off + q0 * a.out.ld, [a.d, a.out.ld]),
                1.0,
            );
            q0 += qs;
        }
    }

    /// Attention within each token, across its heads (each of `d`): a
    /// token's `heads` queries against its own `heads` keys, an
    /// `heads × heads` softmax, then its values; `tokens` of them, one
    /// batch each, the scores scaled by 1/√d.
    pub(crate) fn attend_heads(&mut self, a: &Attend) {
        assert_eq!(a.nq, a.nk, "a token's own heads");
        let (tokens, h, d) = (a.nq, a.heads, a.d);
        let len = tokens * h * h;
        let scores = match self.scores {
            Some(buf) => buf,
            None => {
                let buf = self.buffer(len);
                self.scores = Some(buf);
                buf
            }
        };
        self.grow(scores, len);
        self.bmm(
            (h, h, d),
            tokens,
            (a.q.buf, a.q.off, [a.q.ld, d]),
            (a.k.buf, a.k.off, [a.k.ld, 1, d]),
            (scores, 0, [h * h, h]),
            a.scale,
        );
        let rows = tokens * h;
        let x = rows.clamp(1, 65_535);
        self.push(
            Kernel::Softmax,
            SPARE,
            SPARE,
            scores,
            params(&[rows, h, 0]),
            [x as u32, rows.div_ceil(x) as u32, 1],
        );
        self.bmm(
            (h, d, h),
            tokens,
            (scores, 0, [h * h, h]),
            (a.v.buf, a.v.off, [a.v.ld, d, 1]),
            (a.out.buf, a.out.off, [a.out.ld, d]),
            1.0,
        );
    }
}
