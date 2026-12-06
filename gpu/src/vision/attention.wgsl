// ---- Attention as two batched matrix multiplies around a softmax, compiled
// after conv.wgsl (its bindings and tiles): the scores q · kᵀ · scale for a
// chunk of queries ([`bmm`]), each row's softmax in place ([`softmax`]),
// then the scores times the values ([`bmm`] again).

// ---- A batched matrix multiply: for each head h (the workgroup's z),
// C[h] = A[h] (m × k) · B[h] (k × n) · scale, A from src, B from src2, C to
// dst: A at a_off + h·a_hs + r·lda + kk, B at b_off + h·b_hs + kk·ldbk +
// c·ldbn, C at c_off + h·c_hs + r·ldc + c.
// f0 m, f1 n, f2 k, f3 a_off, f4 a_hs, f5 lda, f6 b_off, f7 b_hs, f8 ldbk,
// f9 ldbn, f10 c_off, f11 c_hs, f12 ldc, f13 scale (f32 bits). Tiles of
// 64 × 64 as `conv`.
@compute @workgroup_size(16, 16)
fn bmm(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let m = p.f0;
    let n = p.f1;
    let k = p.f2;
    let h = wid.z;
    let a_base = p.f3 + h * p.f4;
    let b_base = p.f6 + h * p.f7;
    let row0 = wid.y * 64u;
    let col0 = wid.x * 64u;
    let t = lid.y * 16u + lid.x;
    var acc = Acc(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let ar = row0 + (t / 16u) * 4u;
    let aq = t % 16u;
    let bk = t / 16u;
    let bc = col0 + (t % 16u) * 4u;
    for (var k0 = 0u; k0 < k; k0 += 16u) {
        let ka = k0 + aq;
        var a = vec4<f32>(0.0);
        if (ka < k) {
            for (var j = 0u; j < 4u; j++) {
                if (ar + j < m) {
                    a[j] = src[a_base + (ar + j) * p.f5 + ka];
                }
            }
        }
        tile_a[aq * 16u + t / 16u] = a;
        let kb = k0 + bk;
        var b = vec4<f32>(0.0);
        if (kb < k) {
            for (var j = 0u; j < 4u; j++) {
                if (bc + j < n) {
                    b[j] = src2[b_base + kb * p.f8 + (bc + j) * p.f9];
                }
            }
        }
        tile_b[t] = b;
        workgroupBarrier();
        acc = mm_tile(acc, lid.x, lid.y);
        workgroupBarrier();
    }
    let scale = bitcast<f32>(p.f13);
    let c_base = p.f10 + h * p.f11;
    let r0 = row0 + lid.y * 4u;
    let c0 = col0 + lid.x * 4u;
    let rows = array<vec4<f32>, 4>(acc.r0, acc.r1, acc.r2, acc.r3);
    for (var i = 0u; i < 4u; i++) {
        let r = r0 + i;
        if (r < m) {
            for (var j = 0u; j < 4u; j++) {
                if (c0 + j < n) {
                    dst[c_base + r * p.f12 + c0 + j] = rows[i][j] * scale;
                }
            }
        }
    }
}

// ---- Each row's softmax in place (its exponentials held, `exp_held`: a
// score far below the row's largest is 0 on Metal too), a workgroup a row:
// rows of n scores from f2. f0 rows, f1 n, f2 off.
@compute @workgroup_size(64)
fn softmax(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let r = wid.x + wid.y * groups.x;
    let t = lid.x;
    let live = r < p.f0;
    let rr = min(r, p.f0 - 1u);
    let n = p.f1;
    let base = p.f2 + rr * n;
    var best = -3.0e38;
    for (var j = t; j < n; j += 64u) {
        best = max(best, dst[base + j]);
    }
    let most = max64(t, best);
    var sum = 0.0;
    for (var j = t; j < n; j += 64u) {
        sum += exp_held(dst[base + j] - most);
    }
    let total = sum64(t, sum);
    if (!live) {
        return;
    }
    let inv = 1.0 / total;
    for (var j = t; j < n; j += 64u) {
        dst[base + j] = exp_held(dst[base + j] - most) * inv;
    }
}
