// The vision network's smaller kernels, compiled after `prelude.wgsl`
// and `../common.wgsl`.

// ---- LayerNorm, a workgroup a row: row r's dim values (at off + (r /
// per)·outer + (r % per)·inner, so a row may be a head's slice of a token)
// to zero mean and unit variance, times aux[w_off + d] plus aux[b_off + d].
// f0 rows, f1 dim, f2 src_off, f3 src_outer, f4 src_inner, f5 per, f6
// dst_off, f7 dst_outer, f8 dst_inner, f9 w_off, f10 b_off, f11 eps (f32
// bits), f12 flags (1: the rows are read from dst, in place).
fn ln_read(at: u32) -> f32 {
    if ((p.f12 & 1u) != 0u) {
        return dst[at];
    }
    return src[at];
}

@compute @workgroup_size(64)
fn layernorm(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let r = wid.x + wid.y * groups.x;
    let t = lid.x;
    let live = r < p.f0;
    let dim = p.f1;
    let rr = min(r, p.f0 - 1u);
    let row_in = p.f2 + (rr / p.f5) * p.f3 + (rr % p.f5) * p.f4;
    let row_out = p.f6 + (rr / p.f5) * p.f7 + (rr % p.f5) * p.f8;
    var sum = 0.0;
    for (var d = t; d < dim; d += 64u) {
        sum += ln_read(row_in + d);
    }
    let mean = sum64(t, sum) / f32(dim);
    var squares = 0.0;
    for (var d = t; d < dim; d += 64u) {
        let v = ln_read(row_in + d) - mean;
        squares += v * v;
    }
    let inv = inverseSqrt(sum64(t, squares) / f32(dim) + bitcast<f32>(p.f11));
    if (!live) {
        return;
    }
    for (var d = t; d < dim; d += 64u) {
        dst[row_out + d] = (ln_read(row_in + d) - mean) * inv * aux[p.f9 + d] + aux[p.f10 + d];
    }
}

// ---- Resizing, as PyTorch's bilinear interpolate with the corners
// aligned: dst = src at out's size. f0 views, f1 C, f2 in_h, f3 in_w, f4
// out_h, f5 out_w, f6 src_off, f7 dst_off, f8 src pixel stride, f9 dst
// pixel stride.
fn src_coord(o: u32, n_in: u32, n_out: u32) -> f32 {
    if (n_out <= 1u) {
        return 0.0;
    }
    return f32(o) * f32(n_in - 1u) / f32(n_out - 1u);
}

@compute @workgroup_size(256)
fn resize(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = linear_id(gid, groups);
    let c_n = p.f1;
    let per = p.f4 * p.f5;
    if (i >= p.f0 * per * c_n) {
        return;
    }
    let c = i % c_n;
    let pix = i / c_n;
    let view = pix / per;
    let oy = (pix % per) / p.f5;
    let ox = pix % p.f5;
    let base = p.f6 + view * p.f2 * p.f3 * p.f8 + c;
    let sy = src_coord(oy, p.f2, p.f4);
    let sx = src_coord(ox, p.f3, p.f5);
    let y0 = min(u32(floor(sy)), p.f2 - 1u);
    let x0 = min(u32(floor(sx)), p.f3 - 1u);
    let y1 = min(y0 + 1u, p.f2 - 1u);
    let x1 = min(x0 + 1u, p.f3 - 1u);
    let ly = sy - f32(y0);
    let lx = sx - f32(x0);
    let a = src[base + (y0 * p.f3 + x0) * p.f8];
    let b = src[base + (y0 * p.f3 + x1) * p.f8];
    let cc = src[base + (y1 * p.f3 + x0) * p.f8];
    let d = src[base + (y1 * p.f3 + x1) * p.f8];
    let v = (1.0 - ly) * ((1.0 - lx) * a + lx * b) + ly * ((1.0 - lx) * cc + lx * d);
    dst[p.f7 + (view * per + oy * p.f5 + ox) * p.f9 + c] = v;
}

// ---- A strided copy: dst[d_off + i0·d0 + i1·d1 + i2·d2 + i3] =, += or
// max= src[s_off + i0·s0 + i1·s1 + i2·s2 + i3]. f0..f3 the counts (n3
// innermost), f4 s_off, f5..f7 s0..s2, f8 d_off, f9..f11 d0..d2, f12 the
// mode (0 set, 1 add, 2 the larger of the two).
@compute @workgroup_size(256)
fn copy(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = linear_id(gid, groups);
    if (i >= p.f0 * p.f1 * p.f2 * p.f3) {
        return;
    }
    let i3 = i % p.f3;
    let r2 = i / p.f3;
    let i2 = r2 % p.f2;
    let r1 = r2 / p.f2;
    let i1 = r1 % p.f1;
    let i0 = r1 / p.f1;
    let v = src[p.f4 + i0 * p.f5 + i1 * p.f6 + i2 * p.f7 + i3];
    let at = p.f8 + i0 * p.f9 + i1 * p.f10 + i2 * p.f11 + i3;
    if (p.f12 == 1u) {
        dst[at] += v;
    } else if (p.f12 == 2u) {
        dst[at] = max(dst[at], v);
    } else {
        dst[at] = v;
    }
}

// ---- A depthwise convolution: each channel by its own k × k weights
// (aux[w_off + (ky·k + kx)·C + c]) plus its bias, stride 1, zero padding
// (k - 1) / 2. f0 views, f1 C, f2 h, f3 w, f4 k, f5 src_off, f6 w_off, f7
// b_off, f8 dst_off; both images' channels side by side.
@compute @workgroup_size(256)
fn dwconv(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = linear_id(gid, groups);
    let c_n = p.f1;
    let per = p.f2 * p.f3;
    if (i >= p.f0 * per * c_n) {
        return;
    }
    let c = i % c_n;
    let pix = i / c_n;
    let view = pix / per;
    let y = i32((pix % per) / p.f3);
    let x = i32(pix % p.f3);
    let k = p.f4;
    let half = i32(k / 2u);
    var sum = aux[p.f7 + c];
    for (var ky = 0u; ky < k; ky++) {
        let yy = y + i32(ky) - half;
        if (yy < 0 || yy >= i32(p.f2)) {
            continue;
        }
        for (var kx = 0u; kx < k; kx++) {
            let xx = x + i32(kx) - half;
            if (xx < 0 || xx >= i32(p.f3)) {
                continue;
            }
            let at = ((view * p.f2 + u32(yy)) * p.f3 + u32(xx)) * c_n + c;
            sum += src[p.f5 + at] * aux[p.f6 + (ky * k + kx) * c_n + c];
        }
    }
    dst[p.f8 + i] = sum;
}

// ---- Max pooling over 3 × 3, stride 2, padding 1 (the padding never the
// largest). f0 views, f1 C, f2 in_h, f3 in_w, f4 out_h, f5 out_w, f6
// src_off, f7 dst_off, f8 src pixel stride, f9 dst pixel stride.
@compute @workgroup_size(256)
fn maxpool(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = linear_id(gid, groups);
    let c_n = p.f1;
    let per = p.f4 * p.f5;
    if (i >= p.f0 * per * c_n) {
        return;
    }
    let c = i % c_n;
    let pix = i / c_n;
    let view = pix / per;
    let oy = i32((pix % per) / p.f5);
    let ox = i32(pix % p.f5);
    var best = -3.0e38;
    for (var dy = 0; dy < 3; dy++) {
        let y = oy * 2 + dy - 1;
        if (y < 0 || y >= i32(p.f2)) {
            continue;
        }
        for (var dx = 0; dx < 3; dx++) {
            let x = ox * 2 + dx - 1;
            if (x < 0 || x >= i32(p.f3)) {
                continue;
            }
            let at = (view * p.f2 + u32(y)) * p.f3 + u32(x);
            best = max(best, src[p.f6 + at * p.f8 + c]);
        }
    }
    dst[p.f7 + (view * per + u32(oy) * p.f5 + u32(ox)) * p.f9 + c] = best;
}

// ---- 2-D rotary positions on the queries and keys of a qkv buffer, in
// place: a head's first half turned by its token's row, the second by its
// column, each half's two quarters as a pair, the angle's cosine and sine
// from aux's table (a position's 16 pairs of a cosine and a sine, from
// f6).
// Token 0 is at (0, 0); token t at its patch's row and column plus one, or
// with f5 = 1 every patch at (1, 1). f0 tokens, f1 heads, f2 the row stride, f3
// the grid's columns, f4 C (the keys' offset), f5 mode, f6 the table. The
// heads are 64 wide.
// With f5 = 2 (DINOv3's) the first f7 tokens are not turned, the rest are a
// grid's f8 rows of f3 patches, and a head's two halves are the pairs:
// pair j (< 32) is values j and j + 32, turned by the row for j < 16 (the
// table's entry of the row), by the column after (the entry f8 + column).
@compute @workgroup_size(256)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = linear_id(gid, groups);
    // A token's heads, queries and keys, halves, 16 pairs each.
    if (i >= p.f0 * p.f1 * 2u * 2u * 16u) {
        return;
    }
    if (p.f5 == 2u) {
        rope_prefixed(i);
        return;
    }
    let j = i % 16u;
    let half = (i / 16u) % 2u;
    let which = (i / 32u) % 2u;
    let head = (i / 64u) % p.f1;
    let t = i / (64u * p.f1);
    var pos = 0u;
    if (t > 0u) {
        if (p.f5 == 1u) {
            pos = 1u;
        } else if (half == 0u) {
            pos = (t - 1u) / p.f3 + 1u;
        } else {
            pos = (t - 1u) % p.f3 + 1u;
        }
    }
    let at = t * p.f2 + which * p.f4 + head * 64u + half * 32u + j;
    let cs = aux[p.f6 + pos * 32u + 2u * j];
    let sn = aux[p.f6 + pos * 32u + 2u * j + 1u];
    let a = dst[at];
    let b = dst[at + 16u];
    dst[at] = a * cs - b * sn;
    dst[at + 16u] = b * cs + a * sn;
}

// The rotary positions' DINOv3 mode (`rope`'s f5 = 2) for invocation `i`:
// pair j of a head of a token, its query's or its key's.
fn rope_prefixed(i: u32) {
    let j = i % 32u;
    let which = (i / 32u) % 2u;
    let head = (i / 64u) % p.f1;
    let t = i / (64u * p.f1);
    if (t < p.f7) {
        return;
    }
    let cell = t - p.f7;
    var entry = cell / p.f3;
    var k = j;
    if (j >= 16u) {
        entry = p.f8 + cell % p.f3;
        k = j - 16u;
    }
    let at = t * p.f2 + which * p.f4 + head * 64u + j;
    let cs = aux[p.f6 + entry * 32u + 2u * k];
    let sn = aux[p.f6 + entry * 32u + 2u * k + 1u];
    let a = dst[at];
    let b = dst[at + 32u];
    dst[at] = a * cs - b * sn;
    dst[at + 32u] = b * cs + a * sn;
}

// ---- A map's bilinear samples at points, as PyTorch's grid_sample with
// the corners not aligned and zeros past the edge: dst[d_off + n·d_ld + c]
// = the map (src: f2 rows of f3 pixels, f1 channels each from f4, pixels
// f5 apart) at point n (src2[f6 + 2n]: its y, then its x, in -1..1, the
// pixels' centres at ±(1 - 1/side)). f0 points, f1 C, f2 h, f3 w, f4
// s_off, f5 s_ld, f6 the points' offset, f7 d_off, f8 d_ld.
@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = linear_id(gid, groups);
    if (i >= p.f0 * p.f1) {
        return;
    }
    let c = i % p.f1;
    let n = i / p.f1;
    let y = src2[p.f6 + 2u * n];
    let x = src2[p.f6 + 2u * n + 1u];
    let fx = ((x + 1.0) * f32(p.f3) - 1.0) * 0.5;
    let fy = ((y + 1.0) * f32(p.f2) - 1.0) * 0.5;
    let x0 = floor(fx);
    let y0 = floor(fy);
    let ax = fx - x0;
    let ay = fy - y0;
    var v = 0.0;
    for (var dy = 0; dy < 2; dy++) {
        let yy = i32(y0) + dy;
        let wy = select(1.0 - ay, ay, dy == 1);
        for (var dx = 0; dx < 2; dx++) {
            let xx = i32(x0) + dx;
            let wx = select(1.0 - ax, ax, dx == 1);
            if (yy < 0 || xx < 0 || yy >= i32(p.f2) || xx >= i32(p.f3)) {
                continue;
            }
            let at = (u32(yy) * p.f3 + u32(xx)) * p.f5 + c;
            v += wx * wy * src[p.f4 + at];
        }
    }
    dst[p.f7 + n * p.f8 + c] = v;
}

// ---- A gated blend of two features side by side: dst[d_off + r·C + c] =
// g·a + (1 - g)·b, a = src[s_off + r·s_ld + c], b the same f5 further on,
// g = src2[g_off + r·C + c]. f0 rows, f1 C, f2 s_off, f3 s_ld, f4 g_off,
// f5 b's offset after a, f6 d_off.
@compute @workgroup_size(256)
fn blend(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = linear_id(gid, groups);
    if (i >= p.f0 * p.f1) {
        return;
    }
    let c = i % p.f1;
    let r = i / p.f1;
    let a = src[p.f2 + r * p.f3 + c];
    let b = src[p.f2 + r * p.f3 + p.f5 + c];
    let g = src2[p.f4 + i];
    dst[p.f6 + i] = g * a + (1.0 - g) * b;
}

// ---- A table into dst: dst[d_off + i] = (or +=, f3 = 1) aux[a_off + i % period].
// f0 count, f1 d_off, f2 a_off, f3 mode, f4 period.
@compute @workgroup_size(256)
fn table(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = linear_id(gid, groups);
    if (i >= p.f0) {
        return;
    }
    let v = aux[p.f2 + i % p.f4];
    if (p.f3 == 1u) {
        dst[p.f1 + i] += v;
    } else {
        dst[p.f1 + i] = v;
    }
}
