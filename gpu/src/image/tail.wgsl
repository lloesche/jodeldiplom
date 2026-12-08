// The picture models' tail of the shared matrix multiplies (`../gemm/`:
// `gemm.wgsl` on f32 multiply-adds, `gemm_coop.wgsl` on cooperative
// matrices), what both read and write here: C (m × n, from c_off,
// ldc apart) = A (m × k) times Wᵀ (n rows of k, each row ldw values
// apart, zeros after k), then the tail (`mm_put`). A is f32 rows (from
// a_off, lda apart: both multiples of 4) or a convolution's patches read
// where they lie (`mm_a4`); W is FP8 times a scale per 64 rows and 128 of
// k, bf16, or f32.
//
// Numbers: the engine's `Mul`'s ten (n0 m, n1 n, n2 k, n3 a_off, n4 lda,
// n5 W's first vector of four words, n6 c_off, n7 ldc, n8 the bias's
// offset in `small`, n9 its flags: `MM_*`), then the plan's own, read
// through the functions the plan declares (`plan::MM_NUMBERS`): the
// scales' offset in `small` (`mm_scales`), the scales a row group has
// (`mm_per`), the gates' offset in `src2` (`mm_gates`), ldw (`mm_ldw`, a
// multiple of 32), `MX_*` (`mx_flags`). A convolution's: the input's rows
// and columns (`cv_h`, `cv_w`), its channels (`cv_c`, a multiple of 4),
// the output's columns (`cv_ow`), the kernel's size, stride and padding
// (`cv_size`, `cv_stride`, `cv_pad`), 1 where the input is first doubled
// (`cv_up`, nearest); the group norm's means and inverse spreads in
// `src2` (`gn_at`, a pair per group), its weights' and biases' offsets in
// `small` (`gn_weight`, `gn_bias`), its channels a group (`gn_group`),
// `GN_*` (`gn_flags`); the dispatch's first row of tiles (`mm_y0`: a
// multiply cut into slices).
//
// The flags (declared by the plan): the engine's (the bias added, the
// products added to what is there, and SwiGLU: here each tile's 128
// columns as 64 gates and their 64 ups, silu(gate) · up written at column
// tile/2 + j); W's values bf16 or f32 (else FP8); a convolution's patches
// for A, the products added times a gate per column; a convolution's input
// normalized by its groups first, then SiLU.

// The tail of one value: the bias, then written, added or gated.
fn mm_put(row: u32, col: u32, v0: f32) {
    if (row >= mm_m() || col >= mm_n()) {
        return;
    }
    var v = v0;
    if ((mm_flags() & MM_BIAS) != 0u) {
        v += small[mm_bias() + col];
    }
    let at = mm_c() + row * mm_ldc() + col;
    if ((mx_flags() & MX_GATED) != 0u) {
        dst_put(at, dst_at(at) + src2[mm_gates() + col] * v);
    } else if ((mm_flags() & MM_ADD) != 0u) {
        dst_put(at, dst_at(at) + v);
    } else {
        dst_put(at, v);
    }
}

// Eight rows of one column, `row`.. (`a.x` first), through the tail: the
// column's bias and gate read once, and what is there read for all eight
// before any is written (a read after a write waits for it).
fn mm_put_col8(row: u32, col: u32, a: vec4<f32>, b: vec4<f32>) {
    if (col >= mm_n()) {
        return;
    }
    if (row + 8u > mm_m()) {
        mm_put(row, col, a.x);
        mm_put(row + 1u, col, a.y);
        mm_put(row + 2u, col, a.z);
        mm_put(row + 3u, col, a.w);
        mm_put(row + 4u, col, b.x);
        mm_put(row + 5u, col, b.y);
        mm_put(row + 6u, col, b.z);
        return;
    }
    var bias = 0.0;
    if ((mm_flags() & MM_BIAS) != 0u) {
        bias = small[mm_bias() + col];
    }
    let gated = (mx_flags() & MX_GATED) != 0u;
    var g = 1.0;
    if (gated) {
        g = src2[mm_gates() + col];
    }
    let at = mm_c() + row * mm_ldc() + col;
    let d = mm_ldc();
    var o0 = 0.0; var o1 = 0.0; var o2 = 0.0; var o3 = 0.0;
    var o4 = 0.0; var o5 = 0.0; var o6 = 0.0; var o7 = 0.0;
    if (gated || (mm_flags() & MM_ADD) != 0u) {
        o0 = dst_at(at); o1 = dst_at(at + d); o2 = dst_at(at + 2u * d); o3 = dst_at(at + 3u * d);
        o4 = dst_at(at + 4u * d); o5 = dst_at(at + 5u * d); o6 = dst_at(at + 6u * d); o7 = dst_at(at + 7u * d);
    }
    // Without a gate `g` is 1: o + v, as `mm_put` adds or writes (o is 0).
    dst_put(at, o0 + g * (a.x + bias));
    dst_put(at + d, o1 + g * (a.y + bias));
    dst_put(at + 2u * d, o2 + g * (a.z + bias));
    dst_put(at + 3u * d, o3 + g * (a.w + bias));
    dst_put(at + 4u * d, o4 + g * (b.x + bias));
    dst_put(at + 5u * d, o5 + g * (b.y + bias));
    dst_put(at + 6u * d, o6 + g * (b.z + bias));
    dst_put(at + 7u * d, o7 + g * (b.w + bias));
}

// Four neighbouring columns of one row through the tail.
fn mm_put4(row: u32, col: u32, v: vec4<f32>) {
    mm_put(row, col, v.x);
    mm_put(row, col + 1u, v.y);
    mm_put(row, col + 2u, v.z);
    mm_put(row, col + 3u, v.w);
}

// Four gates `g` and their ups `u` of one row: silu(g) · u written at
// column `col` (of four).
fn mm_swiglu4(row: u32, col: u32, g: vec4<f32>, u: vec4<f32>) {
    if (row >= mm_m()) {
        return;
    }
    let at = mm_c() + row * mm_ldc() + col;
    dst_put4(at >> 2u, vec4<f32>(silu(g.x), silu(g.y), silu(g.z), silu(g.w)) * u);
}

// A's values k0.. k0 + 3 of row `row` (k0 a multiple of 4; zeros past m
// and k).
fn mm_a4(row: u32, k0: u32) -> vec4<f32> {
    if (row >= mm_m() || k0 >= mm_k()) {
        return vec4<f32>(0.0);
    }
    if ((mx_flags() & MX_CONV) == 0u) {
        return src[(mm_a() + row * mm_lda() + k0) >> 2u];
    }
    // The output pixel, the kernel's tap and the input's channels.
    let cin = cv_c();
    let oy = row / cv_ow();
    let ox = row % cv_ow();
    let tap = k0 / cin;
    let ci = k0 % cin;
    let ky = tap / cv_size();
    let kx = tap % cv_size();
    let up = cv_up();
    let iy = i32(oy * cv_stride() + ky) - i32(cv_pad());
    let ix = i32(ox * cv_stride() + kx) - i32(cv_pad());
    if (iy < 0 || ix < 0 || u32(iy) >= (cv_h() << up) || u32(ix) >= (cv_w() << up)) {
        return vec4<f32>(0.0);
    }
    let sy = u32(iy) >> up;
    let sx = u32(ix) >> up;
    var v = src[(mm_a() + (sy * cv_w() + sx) * cin + ci) >> 2u];
    if ((gn_flags() & GN_NORM) != 0u) {
        let g = ci / gn_group();
        let mean = src2[gn_at() + 2u * g];
        let rstd = src2[gn_at() + 2u * g + 1u];
        let w = vec4<f32>(small[gn_weight() + ci], small[gn_weight() + ci + 1u], small[gn_weight() + ci + 2u], small[gn_weight() + ci + 3u]);
        let b = vec4<f32>(small[gn_bias() + ci], small[gn_bias() + ci + 1u], small[gn_bias() + ci + 2u], small[gn_bias() + ci + 3u]);
        v = (v - mean) * rstd * w + b;
        if ((gn_flags() & GN_SILU) != 0u) {
            v = v / (1.0 + exp(min(-v, vec4<f32>(87.0))));
        }
    }
    return v;
}

// A row and a step's k as the multiply holds them where it does
// (`mm_a_row`, `mm_a_k`, `mm_a4_held`: `gemm_coop_rows`, which this
// program does not make): the row's index and k0, the same read.
struct MmRow {
    row: u32,
}

struct MmK {
    k0: u32,
}

fn mm_a_row(row: u32) -> MmRow {
    return MmRow(row);
}

fn mm_a_k(k0: u32) -> MmK {
    return MmK(k0);
}

fn mm_a4_held(r: MmRow, k: MmK) -> vec4<f32> {
    return mm_a4(r.row, k.k0);
}
// A's four values as multiplied: as they were read.
fn mm_a_open(v: vec4<f32>) -> vec4<f32> {
    return v;
}

// The scale of W's row `col` at k0 (FP8).
fn mm_scale(col: u32, k0: u32) -> f32 {
    return small[mm_scales() + (col / 64u) * mm_per() + k0 / 128u];
}

// Eight values of W's row `col` from k0 (a multiple of 8; zeros past n).
struct W8 {
    lo: vec4<f32>,
    hi: vec4<f32>,
}

// Eight values of W's row as they are read (`mm_w_open` makes them
// values): bf16's four words in `a`, f32's eight in `a` and `b`, FP8's
// two words in `a.xy` and their scale in `s`.
struct MmW {
    a: vec4<u32>,
    b: vec4<u32>,
    s: f32,
}

fn mm_w8(col: u32, k0: u32) -> MmW {
    if (col >= mm_n()) {
        return MmW(vec4<u32>(0u), vec4<u32>(0u), 0.0);
    }
    let i = col * mm_ldw() + k0;
    if ((mm_flags() & MM_BF16) != 0u) {
        return MmW(wts[mm_w() + i / 8u], vec4<u32>(0u), 0.0);
    }
    if ((mm_flags() & MM_F32) != 0u) {
        return MmW(wts[mm_w() + i / 4u], wts[mm_w() + i / 4u + 1u], 0.0);
    }
    // The two words of the eight values (a vector's first half or its
    // second).
    let at = mm_w() + i / 16u;
    let half = (i / 4u) & 2u;
    let pair = vec2<u32>(wts[at][half], wts[at][half + 1u]);
    return MmW(vec4<u32>(pair, 0u, 0u), vec4<u32>(0u), mm_scale(col, k0));
}

// W's eight values as multiplied, from what was read.
fn mm_w_open(w: MmW) -> W8 {
    if ((mm_flags() & MM_BF16) != 0u) {
        return W8(vec4<f32>(bf16x2(w.a.x), bf16x2(w.a.y)), vec4<f32>(bf16x2(w.a.z), bf16x2(w.a.w)));
    }
    if ((mm_flags() & MM_F32) != 0u) {
        return W8(bitcast<vec4<f32>>(w.a), bitcast<vec4<f32>>(w.b));
    }
    return W8(e4m3x4(w.a.x) * w.s, e4m3x4(w.a.y) * w.s);
}

// The shared attention's operands (`../attention/attention.wgsl`): the
// queries, keys and values all in `src` (four values a vector, from a
// multiple of 4), the output to `dst`.
fn fa_src4(at: u32) -> vec4<f32> {
    return src[at >> 2u];
}

fn fa_kv4(at: u32) -> vec4<f32> {
    return src[at >> 2u];
}

fn fa_put(at: u32, v: f32) {
    dst_put(at, v);
}