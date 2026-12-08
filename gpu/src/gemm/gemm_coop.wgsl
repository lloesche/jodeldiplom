// The matrix multiply on cooperative matrices (tensor cores): the numbers,
// reads and tails of `gemm.wgsl` (the program's tail's), A rounded to f16
// (clamped to its range) and
// W's values (times their scales) to f16, multiplied a tile of 16 × 16 ×
// 16 at a time into f32 sums (`coop.wgsl`). Tiles of 128 rows × 128
// columns through k in steps of `CM_K` (the layer's: 64, or 32 in 32 KB of
// workgroup memory), the next step's values read while this one is
// multiplied, and rounded to f16 only as they are written to the tiles
// (rounded as they were read, the wait for each read came before the
// multiplies instead of after them: 26 % longer on the 5080; for the same
// reason what the tail does to the values it reads, `mm_a_open` and
// `mm_w_open`, is done here too, not as they are read). The eight
// subgroups of 32 each keep 32 rows × 64 columns: rows 32·(sg / 2)..,
// columns 32·(sg % 2).. and 64 more (so a SwiGLU tile's gate and its up
// are in the same subgroup).

// W's tile in `cm_h`, after A's 128 rows.
const CM_B: u32 = 128u * CM_S;
// The invocations that read a row of A's tile (four values each), and
// the rows between an invocation's: each reads 128 / `CM_R` rows (4, or 8
// where a step is 64), and `CM_K` / 2 values of one row of W.
const CM_Q: u32 = CM_K / 4u;
const CM_R: u32 = 256u / CM_Q;

// Eight of W's values (as `mm_w_open` gives them) written to its tile as
// f16.
fn cm_put_w(at: u32, w: W8) {
    cm_put_held4(at, w.lo);
    cm_put_held4(at + 4u, w.hi);
}

// A row's 8 values of one tile of a subgroup's sums (row lane % 16,
// columns 8·(lane / 16)..), through its 16 × 16 of `cm_f`.
struct Cm8 {
    lo: vec4<f32>,
    hi: vec4<f32>,
}

fn cm_read(c: CmC, sg: u32, lane: u32) -> Cm8 {
    cm_st_c(c, sg * 256u, 16u);
    workgroupBarrier();
    let base = sg * 256u + 8u * (lane / 16u) * 16u + lane % 16u;
    let out = Cm8(
        vec4<f32>(cm_f[base], cm_f[base + 16u], cm_f[base + 32u], cm_f[base + 48u]),
        vec4<f32>(cm_f[base + 64u], cm_f[base + 80u], cm_f[base + 96u], cm_f[base + 112u]),
    );
    workgroupBarrier();
    return out;
}

// One tile of sums through the tail at (row, col): each lane the column
// lane % 16 of rows 8·(lane / 16).., so that each write is of 16
// neighbouring columns of two rows (by rows, each lane's eight columns of
// its own row, a write had touched 32 rows).
fn cm_tail(c: CmC, sg: u32, lane: u32, row: u32, col: u32) {
    cm_st_ct(c, sg * 256u, 16u);
    workgroupBarrier();
    let base = sg * 256u + 128u * (lane / 16u) + lane % 16u;
    let v = Cm8(
        vec4<f32>(cm_f[base], cm_f[base + 16u], cm_f[base + 32u], cm_f[base + 48u]),
        vec4<f32>(cm_f[base + 64u], cm_f[base + 80u], cm_f[base + 96u], cm_f[base + 112u]),
    );
    workgroupBarrier();
    mm_put_col8(row + 8u * (lane / 16u), col + lane % 16u, v.lo, v.hi);
}

// A gate's tile and its up's: silu(gate) · up of each value, at column
// tile/2 + the gate's column.
fn cm_swiglu(g: CmC, u: CmC, sg: u32, lane: u32, row: u32, col: u32) {
    let gv = cm_read(g, sg, lane);
    let uv = cm_read(u, sg, lane);
    let r = row + lane % 16u;
    let c = col + 8u * (lane / 16u);
    mm_swiglu4(r, c, gv.lo, uv.lo);
    mm_swiglu4(r, c + 4u, gv.hi, uv.hi);
}

// Whether the kernel holds its rows of A through k: the entry point is
// made twice, as the plain multiply (false) and as the one holding its
// rows (true; the vision network's `GemmCoopRows`). A convolution's rows
// (`mm_a_row`) taken once and held made it about a quarter quicker, the
// other multiplies 3 % slower; held or not as a kernel's argument, both
// were slower still.
override CM_HELD: bool = false;

@compute @workgroup_size(256)
fn gemm_coop(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    mm_z = wg.z;
    let sg = li / 32u;
    let lane = li % 32u;
    let wm = 32u * (sg / 2u);
    let wn = 32u * (sg % 2u);
    let row0 = (wg.y + mm_y0()) * 128u;
    let col0 = wg.x * 128u;
    // Each invocation reads four values of rows li/CM_Q + CM_R·i of A a
    // step (values 4·(li%CM_Q)..) and CM_K/2 of one row of W (li/2, values
    // (CM_K/2)·(li%2)..); the reads past four rows and 16 of W only where
    // a step is 64. `CM_K > 32u` is a constant: each layer's kernel keeps
    // one side of these branches. They are not loops over arrays: an array
    // indexed in a loop may be kept in memory on Apple's GPUs (common.wgsl,
    // `H64`), and this is the code the Mac has run.
    let ar = li / CM_Q;
    let aq = 4u * (li % CM_Q);
    let wc = li / 2u;
    let wq = (CM_K / 2u) * (li % 2u);
    cm_zero_init(li);
    workgroupBarrier();
    var c00 = cm_zero(); var c01 = cm_zero(); var c02 = cm_zero(); var c03 = cm_zero();
    var c10 = cm_zero(); var c11 = cm_zero(); var c12 = cm_zero(); var c13 = cm_zero();
    // A's rows where they are held (a convolution's patches), and each
    // step's k once for all of them (unused, and so not made, where they
    // are not held; `var`s assigned only there were slower).
    let ra0 = mm_a_row(row0 + ar);
    let ra1 = mm_a_row(row0 + ar + CM_R);
    let ra2 = mm_a_row(row0 + ar + 2u * CM_R);
    let ra3 = mm_a_row(row0 + ar + 3u * CM_R);
    let ra4 = mm_a_row(row0 + ar + 4u * CM_R);
    let ra5 = mm_a_row(row0 + ar + 5u * CM_R);
    let ra6 = mm_a_row(row0 + ar + 6u * CM_R);
    let ra7 = mm_a_row(row0 + ar + 7u * CM_R);
    let kq0 = mm_a_k(aq);
    // A's values through the rows held (`mm_a4_held`), else from the rows'
    // indices (`mm_a4`); written out, not through a function taking both:
    // that one was 20 % slower.
    var na0: vec4<f32>; var na1: vec4<f32>; var na2: vec4<f32>; var na3: vec4<f32>;
    if (CM_HELD) {
        na0 = mm_a4_held(ra0, kq0);
        na1 = mm_a4_held(ra1, kq0);
        na2 = mm_a4_held(ra2, kq0);
        na3 = mm_a4_held(ra3, kq0);
    } else {
        na0 = mm_a4(row0 + ar, aq);
        na1 = mm_a4(row0 + ar + CM_R, aq);
        na2 = mm_a4(row0 + ar + 2u * CM_R, aq);
        na3 = mm_a4(row0 + ar + 3u * CM_R, aq);
    }
    var nw0 = mm_w8(col0 + wc, wq);
    var nw1 = mm_w8(col0 + wc, wq + 8u);
    var na4 = na0; var na5 = na0; var na6 = na0; var na7 = na0;
    var nw2 = nw0; var nw3 = nw0;
    if (CM_K > 32u) {
        if (CM_HELD) {
            na4 = mm_a4_held(ra4, kq0);
            na5 = mm_a4_held(ra5, kq0);
            na6 = mm_a4_held(ra6, kq0);
            na7 = mm_a4_held(ra7, kq0);
        } else {
            na4 = mm_a4(row0 + ar + 4u * CM_R, aq);
            na5 = mm_a4(row0 + ar + 5u * CM_R, aq);
            na6 = mm_a4(row0 + ar + 6u * CM_R, aq);
            na7 = mm_a4(row0 + ar + 7u * CM_R, aq);
        }
        nw2 = mm_w8(col0 + wc, wq + 16u);
        nw3 = mm_w8(col0 + wc, wq + 24u);
    }
    let steps = (mm_k() + CM_K - 1u) / CM_K;
    for (var s = 0u; s < steps; s++) {
        workgroupBarrier();
        cm_put_held4(ar * CM_S + aq, mm_a_open(na0));
        cm_put_held4((ar + CM_R) * CM_S + aq, mm_a_open(na1));
        cm_put_held4((ar + 2u * CM_R) * CM_S + aq, mm_a_open(na2));
        cm_put_held4((ar + 3u * CM_R) * CM_S + aq, mm_a_open(na3));
        let bw = CM_B + wc * CM_S + wq;
        cm_put_w(bw, mm_w_open(nw0));
        cm_put_w(bw + 8u, mm_w_open(nw1));
        if (CM_K > 32u) {
            cm_put_held4((ar + 4u * CM_R) * CM_S + aq, mm_a_open(na4));
            cm_put_held4((ar + 5u * CM_R) * CM_S + aq, mm_a_open(na5));
            cm_put_held4((ar + 6u * CM_R) * CM_S + aq, mm_a_open(na6));
            cm_put_held4((ar + 7u * CM_R) * CM_S + aq, mm_a_open(na7));
            cm_put_w(bw + 16u, mm_w_open(nw2));
            cm_put_w(bw + 24u, mm_w_open(nw3));
        }
        workgroupBarrier();
        if (s + 1u < steps) {
            let k1 = (s + 1u) * CM_K;
            let ka = k1 + aq;
            let kq = mm_a_k(ka);
            if (CM_HELD) {
                na0 = mm_a4_held(ra0, kq);
                na1 = mm_a4_held(ra1, kq);
                na2 = mm_a4_held(ra2, kq);
                na3 = mm_a4_held(ra3, kq);
            } else {
                na0 = mm_a4(row0 + ar, ka);
                na1 = mm_a4(row0 + ar + CM_R, ka);
                na2 = mm_a4(row0 + ar + 2u * CM_R, ka);
                na3 = mm_a4(row0 + ar + 3u * CM_R, ka);
            }
            nw0 = mm_w8(col0 + wc, k1 + wq);
            nw1 = mm_w8(col0 + wc, k1 + wq + 8u);
            if (CM_K > 32u) {
                if (CM_HELD) {
                    na4 = mm_a4_held(ra4, kq);
                    na5 = mm_a4_held(ra5, kq);
                    na6 = mm_a4_held(ra6, kq);
                    na7 = mm_a4_held(ra7, kq);
                } else {
                    na4 = mm_a4(row0 + ar + 4u * CM_R, ka);
                    na5 = mm_a4(row0 + ar + 5u * CM_R, ka);
                    na6 = mm_a4(row0 + ar + 6u * CM_R, ka);
                    na7 = mm_a4(row0 + ar + 7u * CM_R, ka);
                }
                nw2 = mm_w8(col0 + wc, k1 + wq + 16u);
                nw3 = mm_w8(col0 + wc, k1 + wq + 24u);
            }
        }
        for (var kk = 0u; kk < CM_K; kk += 16u) {
            let a0 = cm_ld_at(wm * CM_S + kk, CM_S);
            let a1 = cm_ld_at((wm + 16u) * CM_S + kk, CM_S);
            let b0 = cm_ld_b(CM_B + wn * CM_S + kk, CM_S);
            let b1 = cm_ld_b(CM_B + (wn + 16u) * CM_S + kk, CM_S);
            let b2 = cm_ld_b(CM_B + (wn + 64u) * CM_S + kk, CM_S);
            let b3 = cm_ld_b(CM_B + (wn + 80u) * CM_S + kk, CM_S);
            c00 = cm_mma(a0, b0, c00);
            c01 = cm_mma(a0, b1, c01);
            c02 = cm_mma(a0, b2, c02);
            c03 = cm_mma(a0, b3, c03);
            c10 = cm_mma(a1, b0, c10);
            c11 = cm_mma(a1, b1, c11);
            c12 = cm_mma(a1, b2, c12);
            c13 = cm_mma(a1, b3, c13);
        }
    }
    let r0 = row0 + wm;
    let r1 = r0 + 16u;
    if ((mm_flags() & MM_SWIGLU) != 0u) {
        let oc = col0 / 2u + wn;
        cm_swiglu(c00, c02, sg, lane, r0, oc);
        cm_swiglu(c01, c03, sg, lane, r0, oc + 16u);
        cm_swiglu(c10, c12, sg, lane, r1, oc);
        cm_swiglu(c11, c13, sg, lane, r1, oc + 16u);
        return;
    }
    let ca = col0 + wn;
    cm_tail(c00, sg, lane, r0, ca);
    cm_tail(c01, sg, lane, r0, ca + 16u);
    cm_tail(c02, sg, lane, r0, ca + 64u);
    cm_tail(c03, sg, lane, r0, ca + 80u);
    cm_tail(c10, sg, lane, r1, ca);
    cm_tail(c11, sg, lane, r1, ca + 16u);
    cm_tail(c12, sg, lane, r1, ca + 64u);
    cm_tail(c13, sg, lane, r1, ca + 80u);
}
