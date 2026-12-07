// The vision network's statistics over whole images, compiled after
// `prelude.wgsl` and `../common.wgsl`: a statistic of each group of an
// image's channels in two passes (its parts, [`stats`], then the parts
// summed, [`finish`]), and GroupNorm by those statistics ([`groupnorm`]).
// Then one kernel of SHARP's own (there is no per-model kernel set):
// its inverse depths from its disparity and the largest of it
// ([`inverse_depth`]).

// What a statistic gathers (`ops.rs`'s `Gather`): the sum (the mean once
// finished), the squares about the mean (one over the spread once
// finished), or the largest.
const GATHER_SUM: u32 = 0u;
const GATHER_SQUARES: u32 = 1u;
const GATHER_LARGEST: u32 = 2u;

// ---- A part of a statistic of a group of channels: workgroup (j, g) goes
// over part j's pixels (f4 of them from j·f4) of group g's channels (f2
// from g·f2) and writes to dst[f8 + g·f3 + j] what f9 gathers (GATHER_SQUARES:
// about the group's mean, src2[f7 + 2g]).
// f0 pixels, f1 C, f2 channels a group, f3 parts, f4 pixels a part, f5
// src_off, f6 src pixel stride, f7 the statistics' offset in src2, f8
// dst_off, f9 what is gathered.
@compute @workgroup_size(256)
fn stats(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = lid.x;
    let j = wid.x;
    let g = wid.y;
    let per = p.f2;
    let first = min(j * p.f4, p.f0);
    let last = min(first + p.f4, p.f0);
    let count = (last - first) * per;
    let most = p.f9 == GATHER_LARGEST;
    var mean = 0.0;
    if (p.f9 == GATHER_SQUARES) {
        mean = src2[p.f7 + 2u * g];
    }
    var acc = 0.0;
    if (most) {
        acc = -3.0e38;
    }
    for (var e = t; e < count; e += 256u) {
        let pixel = first + e / per;
        let v = src[p.f5 + pixel * p.f6 + g * per + e % per];
        if (p.f9 == GATHER_SUM) {
            acc += v;
        } else if (p.f9 == GATHER_SQUARES) {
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
// gathers its f0 parts (src[f2 + g·f0 ..]) and writes, as f4 says, the
// mean of its f1 values (GATHER_SUM: dst[f3 + 2g]), one over the root of their
// variance plus eps (GATHER_SQUARES: dst[f3 + 2g + 1]; eps f32 bits in f5), or
// the largest (GATHER_LARGEST: dst[f3 + g]).
// f0 parts, f1 values a group, f2 src_off, f3 dst_off, f4 what is
// gathered, f5 eps.
@compute @workgroup_size(256)
fn finish(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let t = lid.x;
    let g = wid.x;
    let most = p.f4 == GATHER_LARGEST;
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
    if (p.f4 == GATHER_SUM) {
        dst[p.f3 + 2u * g] = total / f32(p.f1);
    } else if (p.f4 == GATHER_SQUARES) {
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

// ---- SHARP's inverse depths, as its feature input takes them (SHARP's
// own; its constants come from `sharp/compose.rs`): a disparity d (src, f0
// values from 0) gives the depth f / d (f the disparity factor,
// src2[f3 + 1]; d held to f5..f6), scaled by one over the nearest of them
// (from the largest disparity, src2[f3]) plus f7, held to f8; written as
// 2 / depth - 1 to dst[f1 + (i / f4)·f2 + i % f4] (f4 values a pixel).
// f0 values, f1 dst_off, f2 dst pixel stride, f3 the statistics' offset,
// f4 values a pixel, f5 and f6 the disparity's range, f7 the nearest's
// eps, f8 the farthest depth (f32 bits each).
@compute @workgroup_size(256)
fn inverse_depth(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = linear_id(gid, groups);
    if (i >= p.f0) {
        return;
    }
    let low = bitcast<f32>(p.f5);
    let high = bitcast<f32>(p.f6);
    let factor = src2[p.f3 + 1u];
    let nearest = factor / clamp(src2[p.f3], low, high);
    let scale = 1.0 / (nearest + bitcast<f32>(p.f7));
    let depth = min(factor / clamp(src[i], low, high) * scale, bitcast<f32>(p.f8));
    dst[p.f1 + (i / p.f4) * p.f2 + i % p.f4] = 2.0 * (1.0 / depth) - 1.0;
}
