// The Gaussians' depth sort: a stable radix sort of (key, value) pairs by
// the key's low bits, eight bits a pass, in three steps a pass. `count`: a
// workgroup counts each digit in its block of keys. `scan`: one workgroup
// turns those counts into where each block's keys of each digit start.
// `scatter`: a workgroup moves its block's pairs there, a row of 256 at a
// time, each pair after those of its digit before it (so equal keys keep
// their order).

struct Pair {
    key: u32,
    value: u32,
};

struct Sort {
    // How many pairs, the pass's shift, how many blocks; unused.
    count: u32,
    shift: u32,
    blocks: u32,
    unused: u32,
};

@group(0) @binding(0) var<uniform> sort: Sort;
@group(0) @binding(1) var<storage, read> src: array<Pair>;
@group(0) @binding(2) var<storage, read_write> dst: array<Pair>;
// Each digit's count in each block, digit after digit; then where they go.
@group(0) @binding(3) var<storage, read_write> counts: array<u32>;

const WIDTH: u32 = 256u;
const ROWS: u32 = 16u;
const BLOCK: u32 = 4096u;
// No digit: a place past the pairs.
const NONE: u32 = 0xffffffffu;

var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> digits: array<u32, 256>;
var<workgroup> offsets: array<u32, 256>;
var<workgroup> sums: array<u32, 256>;

fn digit(key: u32) -> u32 {
    return (key >> sort.shift) & 255u;
}

@compute @workgroup_size(256)
fn count(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) g: vec3<u32>) {
    atomicStore(&hist[t], 0u);
    workgroupBarrier();
    let start = g.x * BLOCK;
    for (var r = 0u; r < ROWS; r++) {
        let i = start + r * WIDTH + t;
        if i < sort.count {
            atomicAdd(&hist[digit(src[i].key)], 1u);
        }
    }
    workgroupBarrier();
    counts[t * sort.blocks + g.x] = atomicLoad(&hist[t]);
}

@compute @workgroup_size(256)
fn scan(@builtin(local_invocation_index) t: u32) {
    // Each thread a digit: its blocks' counts summed, then all digits'
    // sums scanned, then its blocks' starts.
    let row = t * sort.blocks;
    var total = 0u;
    for (var b = 0u; b < sort.blocks; b++) {
        total += counts[row + b];
    }
    sums[t] = total;
    workgroupBarrier();
    for (var step = 1u; step < WIDTH; step = step * 2u) {
        var v = sums[t];
        if t >= step {
            v += sums[t - step];
        }
        workgroupBarrier();
        sums[t] = v;
        workgroupBarrier();
    }
    var at = sums[t] - total;
    for (var b = 0u; b < sort.blocks; b++) {
        let c = counts[row + b];
        counts[row + b] = at;
        at += c;
    }
}

@compute @workgroup_size(256)
fn scatter(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) g: vec3<u32>) {
    offsets[t] = counts[t * sort.blocks + g.x];
    atomicStore(&hist[t], 0u);
    workgroupBarrier();
    let start = g.x * BLOCK;
    for (var r = 0u; r < ROWS; r++) {
        let i = start + r * WIDTH + t;
        var d = NONE;
        var p = Pair(0u, 0u);
        if i < sort.count {
            p = src[i];
            d = digit(p.key);
        }
        digits[t] = d;
        workgroupBarrier();
        if d != NONE {
            var rank = 0u;
            for (var j = 0u; j < t; j++) {
                rank += select(0u, 1u, digits[j] == d);
            }
            dst[offsets[d] + rank] = p;
            atomicAdd(&hist[d], 1u);
        }
        workgroupBarrier();
        offsets[t] += atomicLoad(&hist[t]);
        atomicStore(&hist[t], 0u);
        workgroupBarrier();
    }
}
