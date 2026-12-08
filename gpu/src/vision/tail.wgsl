// The vision network's tail of the shared matrix multiplies (`../gemm/`:
// `gemm.wgsl` on f32 multiply-adds, `gemm_coop.wgsl` on cooperative
// matrices), what both read and write here: C (m × n, from c_off, ldc
// apart) (+)= A (m × k) times W (k × n), then the tail (`mm_put`); in a
// batch of such (the dispatch's z, `mm_z`: an attention's heads), each
// one's A, W and C `vx_a_batch`, `vx_w_batch` and `vx_c_batch` on.
//
// A is f32 rows (from a_off, lda apart), or a convolution's patches read
// where they lie (`VX_CONV`): row r a pixel of the output (view, y, x), k =
// (ky·size + kx)·cin + ci, A the input at (y·stride + ky - pad, x·stride +
// kx - pad), channel ci (0 outside, or the edge reflected, `VX_REFLECT`:
// row -1 reads row 1), its pixels lda apart. W is the weights (`aux`) or
// the second input (`src2`, `VX_W_INPUT`), as k rows of n (value (k, c) at
// w_off + k·ldw + c) or n rows of k (`VX_W_ROWS`: at w_off + c·ldw + k);
// zeros past k on both sides. The weights may be f16 (`VX_W_HALF`): blocks
// of eight rows of a column, four words of two f16s each, block (b, c) at
// w_off + 4·(b·ldw + c) (`Packer::matrix`). The products are scaled (`vx_scale`, f32
// bits), the bias added (`MM_BIAS`), added to what is there (`MM_ADD`),
// then GELU (with the error function), ReLU, ELU or the logistic function
// taken (`VX_*`). With `up` > 1 (a transposed convolution with its stride
// as its size) the output's pixels are spread over up × up, column (dy·up
// + dx)·n/up² + c of row r landing at pixel (y·up + dy, x·up + dx).
//
// Numbers: the engine's `Mul`'s ten (`mm_m` and on), then the network's
// own (`vision::ops::MM_NUMBERS`): ldw, the flags, the batch's three
// strides, the scale, a convolution's input channels, columns and rows
// (`cv_c`, `cv_w`, `cv_h`), the output's columns and rows (`cv_ow`,
// `cv_oh`, as the convolution sees them), size | stride << 8 | pad << 16 |
// up << 24 (`cv_shape`), the dispatch's first row of tiles (`mm_y0`).

// Where a convolution's output pixel reads its patch from: its view's
// first pixel in the input, and its first input row and column (before
// the tap).
struct Patch {
    base: u32,
    y0: i32,
    x0: i32,
}

fn vx_patch(row: u32) -> Patch {
    let per = cv_ow() * cv_oh();
    let rem = row % per;
    let stride = i32((cv_shape() >> 8u) & 255u);
    let pad = i32((cv_shape() >> 16u) & 255u);
    return Patch((row / per) * cv_h() * cv_w(), i32(rem / cv_ow()) * stride - pad, i32(rem % cv_ow()) * stride - pad);
}

// The input's pixel at the patch's tap (ky, kx), its first channel's
// place; -1 outside the input.
fn vx_pixel(at: Patch, ky: u32, kx: u32) -> i32 {
    var y = at.y0 + i32(ky);
    var x = at.x0 + i32(kx);
    let h = i32(cv_h());
    let w = i32(cv_w());
    if ((vx_flags() & VX_REFLECT) != 0u) {
        y = select(y, -y, y < 0);
        y = select(y, 2 * h - 2 - y, y >= h);
        x = select(x, -x, x < 0);
        x = select(x, 2 * w - 2 - x, x >= w);
    }
    if (y < 0 || x < 0 || y >= h || x >= w) {
        return -1;
    }
    return i32(mm_a() + (at.base + u32(y) * cv_w() + u32(x)) * mm_lda());
}

// A's value k of the patch `at` (0 past k).
fn vx_patch_at(at: Patch, k: u32) -> f32 {
    if (k >= mm_k()) {
        return 0.0;
    }
    let cin = cv_c();
    let tap = k / cin;
    let size = cv_shape() & 255u;
    let pixel = vx_pixel(at, tap / size, tap % size);
    if (pixel < 0) {
        return 0.0;
    }
    return src[u32(pixel) + k % cin];
}

// A row's value at `at` of `src`, its k `k` (0 past k).
fn vx_row_at(at: u32, k: u32) -> f32 {
    if (k >= mm_k()) {
        return 0.0;
    }
    return src[at];
}

// A's values k0.. k0 + 3 of row `row` as they are read (k0 a multiple of
// 4; zeros past m and k), the input's ReLU taken later (`mm_a_open`).
fn mm_a4(row: u32, k0: u32) -> vec4<f32> {
    if (row >= mm_m() || k0 >= mm_k()) {
        return vec4<f32>(0.0);
    }
    if ((vx_flags() & VX_CONV) == 0u) {
        let at = mm_a() + mm_z * vx_a_batch() + row * mm_lda() + k0;
        if (k0 + 4u <= mm_k()) {
            return vec4<f32>(src[at], src[at + 1u], src[at + 2u], src[at + 3u]);
        }
        return vec4<f32>(vx_row_at(at, k0), vx_row_at(at + 1u, k0 + 1u), vx_row_at(at + 2u, k0 + 2u), vx_row_at(at + 3u, k0 + 3u));
    }
    let at = vx_patch(row);
    let cin = cv_c();
    if (cin % 4u == 0u) {
        // Four channels of one tap.
        let tap = k0 / cin;
        let size = cv_shape() & 255u;
        let pixel = vx_pixel(at, tap / size, tap % size);
        if (pixel < 0) {
            return vec4<f32>(0.0);
        }
        let i = u32(pixel) + k0 % cin;
        return vec4<f32>(src[i], src[i + 1u], src[i + 2u], src[i + 3u]);
    }
    return vec4<f32>(vx_patch_at(at, k0), vx_patch_at(at, k0 + 1u), vx_patch_at(at, k0 + 2u), vx_patch_at(at, k0 + 3u));
}

// A row as `gemm_coop_rows` reads it (`mm_a_row`, taken once a kernel, in two
// words: held for each of an invocation's eight rows, wider ones slowed the
// other multiplies): its first value's place in `src`, or its
// convolution's patch (`vx_patch`) with its first row and column as 16
// bits each, 32768 on; `yx` all ones past m.
struct MmRow {
    at: u32,
    yx: u32,
}

const VX_NO_ROW: u32 = 0xffffffffu;

fn mm_a_row(row: u32) -> MmRow {
    if (row >= mm_m()) {
        return MmRow(0u, VX_NO_ROW);
    }
    if ((vx_flags() & VX_CONV) == 0u) {
        return MmRow(mm_a() + mm_z * vx_a_batch() + row * mm_lda(), 0u);
    }
    let p = vx_patch(row);
    return MmRow(p.base, (u32(p.y0 + 32768) << 16u) | u32(p.x0 + 32768));
}

// A step's k as the multiply reads it (`mm_a_k`, taken once a step for all
// of an invocation's rows): a convolution's tap (ky, kx) and channel where
// it reads four channels of one tap.
struct MmK {
    k0: u32,
    ky: u32,
    kx: u32,
    ci: u32,
}

fn mm_a_k(k0: u32) -> MmK {
    let cin = cv_c();
    if ((vx_flags() & VX_CONV) == 0u || cin % 4u != 0u) {
        return MmK(k0, 0u, 0u, 0u);
    }
    let tap = k0 / cin;
    let size = cv_shape() & 255u;
    return MmK(k0, tap / size, tap % size, k0 % cin);
}

// `mm_a4` through a row and k as `mm_a_row` and `mm_a_k` take them.
fn mm_a4_held(r: MmRow, k: MmK) -> vec4<f32> {
    let k0 = k.k0;
    if (r.yx == VX_NO_ROW || k0 >= mm_k()) {
        return vec4<f32>(0.0);
    }
    if ((vx_flags() & VX_CONV) == 0u) {
        let at = r.at + k0;
        if (k0 + 4u <= mm_k()) {
            return vec4<f32>(src[at], src[at + 1u], src[at + 2u], src[at + 3u]);
        }
        return vec4<f32>(vx_row_at(at, k0), vx_row_at(at + 1u, k0 + 1u), vx_row_at(at + 2u, k0 + 2u), vx_row_at(at + 3u, k0 + 3u));
    }
    let at = Patch(r.at, i32(r.yx >> 16u) - 32768, i32(r.yx & 0xffffu) - 32768);
    if (cv_c() % 4u == 0u) {
        // Four channels of one tap.
        let pixel = vx_pixel(at, k.ky, k.kx);
        if (pixel < 0) {
            return vec4<f32>(0.0);
        }
        let i = u32(pixel) + k.ci;
        return vec4<f32>(src[i], src[i + 1u], src[i + 2u], src[i + 3u]);
    }
    return vec4<f32>(vx_patch_at(at, k0), vx_patch_at(at, k0 + 1u), vx_patch_at(at, k0 + 2u), vx_patch_at(at, k0 + 3u));
}

// A's four values as multiplied: ReLU where the input asks for it.
fn mm_a_open(v: vec4<f32>) -> vec4<f32> {
    return select(v, max(v, vec4<f32>(0.0)), (vx_flags() & VX_RELU_IN) != 0u);
}

// W's value at `i`, of the weights or the second input.
fn vx_w(i: u32) -> f32 {
    if ((vx_flags() & VX_W_INPUT) != 0u) {
        return src2[i];
    }
    return aux[i];
}

// W's value `j` of eight from `first`, `step` apart (0 past k: its k is
// k0 + j).
fn vx_w_at(first: u32, step: u32, j: u32, k0: u32) -> f32 {
    if (k0 + j >= mm_k()) {
        return 0.0;
    }
    return vx_w(first + j * step);
}

// Eight values of W's column `col` from k0 (a multiple of 8; zeros past n
// and k) as they are read: f16 weights still as their words, in `lo`'s
// bits (`mm_w_open` takes them apart).
struct W8 {
    lo: vec4<f32>,
    hi: vec4<f32>,
}

fn mm_w8(col: u32, k0: u32) -> W8 {
    if (col >= mm_n() || k0 >= mm_k()) {
        return W8(vec4<f32>(0.0), vec4<f32>(0.0));
    }
    let base = mm_w() + mm_z * vx_w_batch();
    if ((vx_flags() & VX_W_HALF) != 0u) {
        // The block of rows k0.. k0 + 7 of the column (zeros past k).
        let i = base + 4u * ((k0 / 8u) * mm_ldw() + col);
        return W8(vec4<f32>(aux[i], aux[i + 1u], aux[i + 2u], aux[i + 3u]), vec4<f32>(0.0));
    }
    var first = base + k0 * mm_ldw() + col;
    var step = mm_ldw();
    if ((vx_flags() & VX_W_ROWS) != 0u) {
        first = base + col * mm_ldw() + k0;
        step = 1u;
    }
    if (k0 + 8u <= mm_k()) {
        let i = array<u32, 8>(first, first + step, first + 2u * step, first + 3u * step, first + 4u * step, first + 5u * step, first + 6u * step, first + 7u * step);
        if ((vx_flags() & VX_W_INPUT) != 0u) {
            return W8(vec4<f32>(src2[i[0]], src2[i[1]], src2[i[2]], src2[i[3]]), vec4<f32>(src2[i[4]], src2[i[5]], src2[i[6]], src2[i[7]]));
        }
        return W8(vec4<f32>(aux[i[0]], aux[i[1]], aux[i[2]], aux[i[3]]), vec4<f32>(aux[i[4]], aux[i[5]], aux[i[6]], aux[i[7]]));
    }
    return W8(
        vec4<f32>(vx_w_at(first, step, 0u, k0), vx_w_at(first, step, 1u, k0), vx_w_at(first, step, 2u, k0), vx_w_at(first, step, 3u, k0)),
        vec4<f32>(vx_w_at(first, step, 4u, k0), vx_w_at(first, step, 5u, k0), vx_w_at(first, step, 6u, k0), vx_w_at(first, step, 7u, k0)),
    );
}

// W's eight values as multiplied: f16 weights' words taken apart (the
// first of each word's two in its low half). A word's bits are never a
// NaN's or an infinity's as an f32 (its high f16's exponent, clamped, is
// never all ones), so they pass through f32s as they are.
fn mm_w_open(w: W8) -> W8 {
    if ((vx_flags() & VX_W_HALF) == 0u) {
        return w;
    }
    let b = bitcast<vec4<u32>>(w.lo);
    return W8(vec4<f32>(unpack2x16float(b.x), unpack2x16float(b.y)), vec4<f32>(unpack2x16float(b.z), unpack2x16float(b.w)));
}

// What the tail takes from a column: its channel `c` and its place `d` in
// a transposed convolution's stride × stride pixels (`up` > 1), its bias.
struct VxCol {
    col: u32,
    c: u32,
    d: u32,
    up: u32,
    bias: f32,
}

fn vx_col(col: u32) -> VxCol {
    let up = cv_shape() >> 24u;
    var c = col;
    var d = 0u;
    if (up > 1u) {
        let n = mm_n() / (up * up);
        d = col / n;
        c = col % n;
    }
    var bias = 0.0;
    if ((mm_flags() & MM_BIAS) != 0u) {
        bias = aux[mm_bias() + c];
    }
    return VxCol(col, c, d, up, bias);
}

// The tail of one value: scaled, the bias, added to what is there, the
// activation; written where its pixel lands.
fn mm_put(row: u32, col: u32, value: f32) {
    if (row < mm_m() && col < mm_n()) {
        let k = vx_col(col);
        let at = vx_at(row, k);
        vx_end(at, k, value, vx_old(at));
    }
}

// The tail of eight values of one column, rows `row`.. (`a.x` first): the
// column's part taken once, and what is there read for all eight before
// any is written (a read after a write waits for it). On the 5080 their
// writes came 5 to 15 % sooner than one value at a time.
fn mm_put_col8(row: u32, col: u32, a: vec4<f32>, b: vec4<f32>) {
    if (col >= mm_n()) {
        return;
    }
    let k = vx_col(col);
    // The rows past the matrix's end: their places are never read or
    // written.
    let left = min(mm_m() - min(row, mm_m()), 8u);
    let at0 = vx_at(row, k);
    let at1 = vx_at(row + 1u, k);
    let at2 = vx_at(row + 2u, k);
    let at3 = vx_at(row + 3u, k);
    let at4 = vx_at(row + 4u, k);
    let at5 = vx_at(row + 5u, k);
    let at6 = vx_at(row + 6u, k);
    let at7 = vx_at(row + 7u, k);
    var o0 = 0.0; var o1 = 0.0; var o2 = 0.0; var o3 = 0.0;
    var o4 = 0.0; var o5 = 0.0; var o6 = 0.0; var o7 = 0.0;
    if (left == 8u) {
        o0 = vx_old(at0); o1 = vx_old(at1); o2 = vx_old(at2); o3 = vx_old(at3);
        o4 = vx_old(at4); o5 = vx_old(at5); o6 = vx_old(at6); o7 = vx_old(at7);
        vx_end(at0, k, a.x, o0); vx_end(at1, k, a.y, o1);
        vx_end(at2, k, a.z, o2); vx_end(at3, k, a.w, o3);
        vx_end(at4, k, b.x, o4); vx_end(at5, k, b.y, o5);
        vx_end(at6, k, b.z, o6); vx_end(at7, k, b.w, o7);
        return;
    }
    if (left > 0u) { vx_end(at0, k, a.x, vx_old(at0)); }
    if (left > 1u) { vx_end(at1, k, a.y, vx_old(at1)); }
    if (left > 2u) { vx_end(at2, k, a.z, vx_old(at2)); }
    if (left > 3u) { vx_end(at3, k, a.w, vx_old(at3)); }
    if (left > 4u) { vx_end(at4, k, b.x, vx_old(at4)); }
    if (left > 5u) { vx_end(at5, k, b.y, vx_old(at5)); }
    if (left > 6u) { vx_end(at6, k, b.z, vx_old(at6)); }
}

// Where a row's value of a column is written.
fn vx_at(row: u32, k: VxCol) -> u32 {
    if (k.up > 1u) {
        let up = k.up;
        let per = cv_ow() * cv_oh();
        let rem = row % per;
        let y = (rem / cv_ow()) * up + k.d / up;
        let x = (rem % cv_ow()) * up + k.d % up;
        return mm_c() + (((row / per) * cv_oh() * up + y) * cv_ow() * up + x) * mm_ldc() + k.c;
    }
    return mm_c() + mm_z * vx_c_batch() + row * mm_ldc() + k.col;
}

// What is there to be added to (`MM_ADD`), else 0.
fn vx_old(at: u32) -> f32 {
    if ((mm_flags() & MM_ADD) != 0u) {
        return dst[at];
    }
    return 0.0;
}

fn vx_end(at: u32, k: VxCol, value: f32, old: f32) {
    var v = value * bitcast<f32>(vx_scale()) + k.bias;
    if ((mm_flags() & MM_ADD) != 0u) {
        v += old;
    }
    let flags = vx_flags();
    if ((flags & VX_GELU) != 0u) {
        v = gelu(v);
    }
    if ((flags & VX_RELU) != 0u) {
        v = max(v, 0.0);
    }
    if ((flags & VX_ELU) != 0u) {
        v = select(v, exp_held(min(v, 0.0)) - 1.0, v < 0.0);
    }
    if ((flags & VX_SIGMOID) != 0u) {
        v = 1.0 / (1.0 + exp_held(-v));
    }
    dst[at] = v;
}

// Four neighbouring columns of one row through the tail.
fn mm_put4(row: u32, col: u32, v: vec4<f32>) {
    mm_put(row, col, v.x);
    mm_put(row, col + 1u, v.y);
    mm_put(row, col + 2u, v.z);
    mm_put(row, col + 3u, v.w);
}

// SwiGLU's pairs (`MM_SWIGLU`; no vision network asks for them): silu(g)
// · u of four gates and their ups through the tail at column `col`.
fn mm_swiglu4(row: u32, col: u32, g: vec4<f32>, u: vec4<f32>) {
    let s = g / (vec4<f32>(1.0) + exp(min(-g, vec4<f32>(87.0))));
    mm_put4(row, col, s * u);
}

// The shared attention's operands (`../attention/attention.wgsl`): the
// queries in `src`, the keys and values in `src2` (the same buffer bound
// twice where they lie together), the output to `dst`.
fn fa_src4(at: u32) -> vec4<f32> {
    return vec4<f32>(src[at], src[at + 1u], src[at + 2u], src[at + 3u]);
}

fn fa_kv4(at: u32) -> vec4<f32> {
    return vec4<f32>(src2[at], src2[at + 1u], src2[at + 2u], src2[at + 3u]);
}

fn fa_put(at: u32, v: f32) {
    dst[at] = v;
}