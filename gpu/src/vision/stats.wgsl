// The vision network's statistics over whole images, compiled after
// `prelude.wgsl` and `../common.wgsl`: a statistic of each group of an
// image's channels in two passes (its parts, [`stats`], then the parts
// summed, [`finish`]), GroupNorm by those statistics ([`groupnorm`]), and
// SHARP's inverse depths from its disparity and the largest of it
// ([`inverse_depth`]).

// The sum, or the largest, of `v` over a workgroup of 256 (every
// invocation calls it, and gets it), in a tree.
fn fold256(li: u32, v: f32, most: bool) -> f32 {
    workgroupBarrier();
    red256[li] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) {
            let other = red256[li + s];
            if (most) {
                red256[li] = max(red256[li], other);
            } else {
                red256[li] = red256[li] + other;
            }
        }
        workgroupBarrier();
    }
    return red256[0];
}

// ---- A part of a statistic of a group of channels: workgroup (j, g) goes
// over part j's pixels (f4 of them from j·f4) of group g's channels (f2
// from g·f2) and writes to dst[f8 + g·f3 + j] their sum (f9 = 0), their
// squares about the group's mean (src2[f7 + 2g]; f9 = 1), or the largest
// of them (f9 = 2).
// f0 pixels, f1 C, f2 channels a group, f3 parts, f4 pixels a part, f5
// src_off, f6 src pixel stride, f7 the statistics' offset in src2, f8
// dst_off, f9 mode.
@compute @workgroup_size(256)
fn stats(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = lid.x;
    let j = wid.x;
    let g = wid.y;
    let per = p.f2;
    let first = min(j * p.f4, p.f0);
    let last = min(first + p.f4, p.f0);
    let count = (last - first) * per;
    let most = p.f9 == 2u;
    var mean = 0.0;
    if (p.f9 == 1u) {
        mean = src2[p.f7 + 2u * g];
    }
    var acc = 0.0;
    if (most) {
        acc = -3.0e38;
    }
    for (var e = t; e < count; e += 256u) {
        let pixel = first + e / per;
        let v = src[p.f5 + pixel * p.f6 + g * per + e % per];
        if (p.f9 == 0u) {
            acc += v;
        } else if (p.f9 == 1u) {
            let d = v - mean;
            acc += d * d;
        } else {
            acc = max(acc, v);
        }
    }
    let total = fold256(t, acc, most);
    if (t == 0u) {
        dst[p.f8 + g * p.f3 + j] = total;
    }
}

// ---- A statistic of each group from its parts ([`stats`]): workgroup g
// sums its f0 parts (src[f2 + g·f0 ..]) and writes the mean of its f1
// values (f4 = 0: dst[f3 + 2g]), one over the root of their variance plus
// eps (f4 = 1: dst[f3 + 2g + 1]; eps f32 bits in f5), or the largest
// (f4 = 2: dst[f3 + g]).
// f0 parts, f1 values a group, f2 src_off, f3 dst_off, f4 mode, f5 eps.
@compute @workgroup_size(256)
fn finish(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = lid.x;
    let g = wid.x;
    let most = p.f4 == 2u;
    var acc = 0.0;
    if (most) {
        acc = -3.0e38;
    }
    for (var j = t; j < p.f0; j += 256u) {
        let v = src[p.f2 + g * p.f0 + j];
        if (most) {
            acc = max(acc, v);
        } else {
            acc += v;
        }
    }
    let total = fold256(t, acc, most);
    if (t != 0u) {
        return;
    }
    if (p.f4 == 0u) {
        dst[p.f3 + 2u * g] = total / f32(p.f1);
    } else if (p.f4 == 1u) {
        dst[p.f3 + 2u * g + 1u] = inverseSqrt(total / f32(p.f1) + bitcast<f32>(p.f5));
    } else {
        dst[p.f3 + g] = total;
    }
}

// ---- GroupNorm: each value of src to its group's mean and spread (src2:
// a group's mean and one over its spread side by side, from f5), times
// aux[f6 + c] plus aux[f7 + c], ReLU after it where f10 & 1.
// f0 pixels, f1 C, f2 channels a group, f3 src_off, f4 src pixel stride,
// f5 the statistics' offset, f6 w_off, f7 b_off, f8 dst_off, f9 dst pixel
// stride, f10 flags.
@compute @workgroup_size(256)
fn groupnorm(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = linear_id(gid, groups);
    if (i >= p.f0 * p.f1) {
        return;
    }
    let c = i % p.f1;
    let pixel = i / p.f1;
    let g = c / p.f2;
    let mean = src2[p.f5 + 2u * g];
    let inv = src2[p.f5 + 2u * g + 1u];
    var v = (src[p.f3 + pixel * p.f4 + c] - mean) * inv * aux[p.f6 + c] + aux[p.f7 + c];
    if ((p.f10 & 1u) != 0u) {
        v = max(v, 0.0);
    }
    dst[p.f8 + pixel * p.f9 + c] = v;
}

// ---- SHARP's inverse depths, as its feature input takes them: a
// disparity d (src, f0 values from 0) gives the depth f / d (f the
// disparity factor, src2[f3 + 1]; d held to 1e-4..1e4), scaled so that
// the nearest of them (from the largest disparity, src2[f3]) is 1, held
// to 100; written as 2 / depth - 1 to dst[f1 + (i / f4)·f2 + i % f4] (f4
// values a pixel).
// f0 values, f1 dst_off, f2 dst pixel stride, f3 the statistics' offset,
// f4 values a pixel.
@compute @workgroup_size(256)
fn inverse_depth(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = linear_id(gid, groups);
    if (i >= p.f0) {
        return;
    }
    let factor = src2[p.f3 + 1u];
    let nearest = factor / clamp(src2[p.f3], 1e-4, 1e4);
    let scale = 1.0 / (nearest + 1e-6);
    let depth = min(factor / clamp(src[i], 1e-4, 1e4) * scale, 100.0);
    dst[p.f1 + (i / p.f4) * p.f2 + i % p.f4] = 2.0 * (1.0 / depth) - 1.0;
}
