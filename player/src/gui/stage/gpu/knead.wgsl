// The dough worked on the GPU (`knead.rs`): one step of the push for each
// word of a round, each cell of its strip (`DYE_S` along by `DYE_T`
// across, in units of the string's half width) read from one layer of its
// slot and written to the other. What the step does to a cell, in order:
// a fold easing in (a smooth displacement across its column from the
// column as it was when the fold reached it, kept in the slot's third
// layer), else, inside the yield zone, the push (the cell's dough fetched
// from where the flow brought it, a few small steps back along the flow)
// and the kneading (the dough evened out with its neighbours, inside the
// zone and a little past its edge ahead, where the pushed dough meets the
// old); then the new dough pressed in at the source, always whole.
//
// The sparkles and the confetti are bits carried in the dough: each comes
// in at the source as the source passes its place, then is moved by the
// same push and folds as the dough and freezes with it (`bit_step`, in the
// same dispatch as the cells); after a frame's steps each word's bits are
// put into a grid of square cells over its strip (`knead_clear`,
// `knead_splat`), each cell holding the one bit it has, which the clay
// shader reads round each pixel. The grids lie in the dye buffer after the
// strips (`GRID_BASE`), bound here as a range of their own (`grids`), so
// the strips' cells are loaded and stored plainly and only the grids'
// splat is atomic.
//
// The constants come before it (`knead.rs`: `DYE_S`, `DYE_T`, the zone's
// shape, the grid's, `BITS_MAX`, `KNEAD_WORDS`), and the plates' maths
// (its hash).

// A word's step (`knead.rs`'s `Step`): its slot, the layer read and the
// layer written, its first column and how many; its seed, how many
// sparkles and chips it has; its length, the progress after the step, how
// well it is sung (0 shakily to 1 well), the source's flux over the step;
// where the source is (along, across), where it was along, the drag over
// the step; where it was across, the drag's two waves (frequencies,
// phases), their mean, the yield's edge's two phases; each fold's wave
// (its length's share, its phase).
struct Step {
    slot: u32,
    src_layer: u32,
    dst_layer: u32,
    first: u32,
    columns: u32,
    seed: u32,
    specks: u32,
    chips: u32,
    long: f32,
    progress: f32,
    quality: f32,
    flux: f32,
    sx: f32,
    sy: f32,
    was_x: f32,
    drag: f32,
    was_y: f32,
    w1: f32,
    w2: f32,
    p1: f32,
    p2: f32,
    mean: f32,
    edge_a: f32,
    edge_b: f32,
    fold0_len: f32,
    fold0_phase: f32,
    fold1_len: f32,
    fold1_phase: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
};

struct Round {
    steps: array<Step, KNEAD_WORDS>,
};

// The strips: each cell its share of the new dough.
@group(0) @binding(0) var<storage, read_write> dye: array<f32>;
// Each slot's grid of bits (packed: a chip or not, the bit's own number,
// where in the cell; 0 none): the same buffer from `GRID_BASE` on.
@group(0) @binding(3) var<storage, read_write> grids: array<atomic<u32>>;
@group(0) @binding(1) var<uniform> rounds_in: Round;
// Each word's bits: where along and across, where across it was when the
// fold moving it reached it, which fold that is (-1 none); not come in
// yet: far before the word.
@group(0) @binding(2) var<storage, read_write> bits: array<vec4<f32>>;

// A bit not come in yet lies here.
const UNBORN: f32 = -1.0e4;

fn cell_at(slot: u32, layer: u32, i: u32, j: u32) -> u32 {
    return ((slot * 3u + layer) * DYE_T + j) * DYE_S + i;
}

fn load(slot: u32, layer: u32, i: u32, j: u32) -> f32 {
    return dye[cell_at(slot, layer, i, j)];
}

fn store(slot: u32, layer: u32, i: u32, j: u32, v: f32) {
    dye[cell_at(slot, layer, i, j)] = clamp(v, 0.0, 1.0);
}

// The layer read between its cells at (`fi`, `fj`) cells, linearly, its
// edges held.
fn fetch(slot: u32, layer: u32, fi: f32, fj: f32) -> f32 {
    let x = clamp(fi, 0.0, f32(DYE_S - 1u));
    let y = clamp(fj, 0.0, f32(DYE_T - 1u));
    let i0 = u32(floor(x));
    let j0 = u32(floor(y));
    let i1 = min(i0 + 1u, DYE_S - 1u);
    let j1 = min(j0 + 1u, DYE_T - 1u);
    let f = vec2<f32>(x - f32(i0), y - f32(j0));
    let a = mix(load(slot, layer, i0, j0), load(slot, layer, i1, j0), f.x);
    let b = mix(load(slot, layer, i0, j1), load(slot, layer, i1, j1), f.x);
    return mix(a, b, f.y);
}

// The drag's shape across the string (`t`, -1 to 1): a couple of waves,
// the word's own, its mean over the width taken away (so it carries no
// dough through the walls); and its integral from the wall at -1 (the
// stream function's profile, 0 at both walls).
fn drag_shape(t: f32, st: Step) -> vec2<f32> {
    let a = 0.6 * sin(st.w1 * t + st.p1) + 0.4 * sin(st.w2 * t + st.p2);
    // The integrals of each wave from -1.
    let i1 = 0.6 * (cos(st.p1 - st.w1) - cos(st.w1 * t + st.p1)) / st.w1;
    let i2 = 0.4 * (cos(st.p2 - st.w2) - cos(st.w2 * t + st.p2)) / st.w2;
    return vec2<f32>(a - st.mean, i1 + i2 - st.mean * (t + 1.0));
}

// How far `p` is from the source as the yield takes it: nearer its edge
// across than along (the zone a lobe round the source, its front curved),
// its edge wavering a little, the word's own; and how that changes along
// and across (the wavering's own slope let be).
fn yield_reach(p: vec2<f32>, st: Step) -> vec3<f32> {
    let d = vec2<f32>(p.x - st.sx, (p.y - st.sy) * ZONE_ROUND);
    let rho = max(length(d), 1e-4);
    let waver = (0.25 * sin(3.4 * p.y + st.edge_a) + 0.25 * sin(5.3 * p.y + st.edge_b)) * ZONE_WAVER * ZONE_REACH;
    return vec3<f32>(rho + waver, d.x / rho, d.y * ZONE_ROUND / rho);
}

// The yield at `p`: 1 near the source, 0 past the zone's reach, falling
// off sharply between; and how it changes along and across.
fn yield_of(p: vec2<f32>, st: Step) -> vec3<f32> {
    let lo = 0.6 * ZONE_REACH;
    let r = yield_reach(p, st);
    let u = clamp((r.x - lo) / (ZONE_REACH - lo), 0.0, 1.0);
    let m = 1.0 - u * u * (3.0 - 2.0 * u);
    var slope = 0.0;
    if r.x > lo && r.x < ZONE_REACH {
        slope = -6.0 * u * (1.0 - u) / (ZONE_REACH - lo);
    }
    return vec3<f32>(m, slope * r.y, slope * r.z);
}

// How far the dough at `p` moves over a step: the source's push (a
// source of new dough between the walls, its images in them keeping it
// inside: what comes in shoves the old aside and ahead, never through
// it), and the drag (layers across the string sliding past each other: a
// stream function, so it neither makes nor loses dough), both felt only
// in the yield zone. No momentum: the flow is the source's now, nothing
// carried from the step before.
fn knead_flow(p: vec2<f32>, st: Step) -> vec2<f32> {
    var u = vec2<f32>(0.0);
    for (var k = -2; k <= 2; k = k + 1) {
        var ty = st.sy;
        if (k & 1) != 0 {
            ty = -st.sy;
        }
        ty = ty + 2.0 * f32(k);
        let d = p - vec2<f32>(st.sx, ty);
        u = u + d / (dot(d, d) + ZONE_EPS * ZONE_EPS);
    }
    u = u * (st.flux / 6.2831853);
    u.y = u.y * max(1.0 - p.y * p.y, 0.0);
    let y = yield_of(p, st);
    // The drag as the curl of the yield times its profile: u = d(m psi)/dt,
    // v = -d(m psi)/ds.
    let drag = drag_shape(clamp(p.y, -1.0, 1.0), st) * st.drag;
    return vec2<f32>(y.x * (u.x + drag.x) + y.z * drag.y, y.x * u.y - y.y * drag.y);
}

// Where the dough now at `p` was before the step (`dir` -1), or where the
// dough at `p` goes over it (`dir` 1): along the flow in a few midpoint
// steps.
fn knead_follow(p: vec2<f32>, st: Step, dir: f32) -> vec2<f32> {
    var x = p;
    for (var n = 0; n < KNEAD_SUBSTEPS; n = n + 1) {
        let v1 = dir * knead_flow(x, st) / f32(KNEAD_SUBSTEPS);
        let v2 = dir * knead_flow(x + 0.5 * v1, st) / f32(KNEAD_SUBSTEPS);
        x = x + v2;
        x.y = clamp(x.y, -1.0, 1.0);
    }
    return x;
}

// Where fold `k`'s line lies across the string at `s` (0 to 1): a smooth
// wave along the string, the word's own.
fn fold_mid(s: f32, k: u32, st: Step) -> f32 {
    var h = vec2<f32>(st.fold0_len, st.fold0_phase);
    if k == 1u {
        h = vec2<f32>(st.fold1_len, st.fold1_phase);
    }
    let wave = (2.5 + 2.0 * h.x) * 2.0;
    let m = 0.5 + 0.2 * sin(6.2831853 * s / wave + 6.2831853 * h.y) + 0.08 * sin(6.2831853 * s / (0.37 * wave) + 3.0 * h.x);
    return clamp(m, 0.2, 0.8);
}

// How far fold `k` has come at `s` after the step and before it, and its
// weight: each fold eases in column by column as the source passes, the
// first always, the second as shakily as the word is sung. A fold starts
// where the push and the kneading have let the dough be (so every column
// it takes is taken as the zone left it, and neighbouring columns taken
// a step apart match: no seam).
fn fold_at(s: f32, k: u32, st: Step) -> vec3<f32> {
    let start_at = ZONE * (FOLD_FROM + 0.22 * f32(k));
    let ramp = 0.18 * ZONE;
    let now = smoothstep(start_at, start_at + ramp, st.sx - s);
    let before = smoothstep(start_at, start_at + ramp, st.was_x - s);
    var weight = 1.0;
    if k == 1u {
        weight = 1.0 - st.quality;
    }
    return vec3<f32>(now, before, weight);
}

// The source's core, where the new dough comes in whole: a little wider
// the better the word is sung (less of the old left at the walls).
fn knead_core(st: Step) -> f32 {
    return ZONE_CORE * (1.0 + 0.4 * st.quality);
}

// How far `p` is from the segment from `a` to `b`.
fn segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ba = b - a;
    let h = clamp(dot(p - a, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(p - a - ba * h);
}

// A bit's own four numbers: its place among its word's (where it comes
// in), where in the core, which way, and the rest.
fn bit_hash(k: u32, seed: u32) -> vec4<f32> {
    return h4(vec2<i32>(i32(k), i32(seed % 65521u)), 91u);
}

// The word's strip at the start: all the background dough in all three
// layers; its bits not come in yet.
@compute @workgroup_size(16, 4, 1)
fn knead_start(@builtin(global_invocation_id) id: vec3<u32>) {
    let st = rounds_in.steps[id.z];
    let i = id.x;
    let j = id.y;
    if i >= DYE_S || j >= DYE_T {
        return;
    }
    for (var l = 0u; l < 3u; l = l + 1u) {
        store(st.slot, l, i, j, 0.0);
    }
    let k = j * DYE_S + i;
    if k < BITS_MAX {
        bits[st.slot * BITS_MAX + k] = vec4<f32>(UNBORN, 0.0, 0.0, -1.0);
    }
}

// The step: each invocation one bit of the word's (by its place in the
// dispatch) and one cell of its columns.
@compute @workgroup_size(16, 4, 1)
fn knead_step(@builtin(global_invocation_id) id: vec3<u32>) {
    let st = rounds_in.steps[id.z];
    bit_step(st, id.x * DYE_T + id.y);
    let i = st.first + id.x;
    let j = id.y;
    if id.x >= st.columns || i >= DYE_S || j >= DYE_T {
        return;
    }
    let slot = st.slot;
    let src_layer = st.src_layer;
    let ds = st.long / f32(DYE_S);
    let dt = 2.0 / f32(DYE_T);
    let s = (f32(i) + 0.5) * ds;
    let t = -1.0 + (f32(j) + 0.5) * dt;
    let cur = load(slot, src_layer, i, j);
    var v = cur;
    var folded = false;
    var snapped = false;
    for (var k = 0u; k < 2u; k = k + 1u) {
        let f = fold_at(s, k, st);
        if f.x <= f.y || f.x <= 0.0 {
            continue;
        }
        let mid = fold_mid(s, k, st);
        let yd = (f32(j) + 0.5) / f32(DYE_T);
        var y = yd;
        if k == 1u {
            y = 1.0 - yd;
        }
        var src = (1.0 - y) / (1.0 - mid);
        if y < mid {
            src = y / mid;
        }
        let at = (yd + (src - yd) * f.x * f.z) * f32(DYE_T) - 0.5;
        // The column as it was when the fold reached it: now, where it
        // reaches it this step (kept for the steps after).
        var layer = 2u;
        if f.y <= 0.0 {
            layer = src_layer;
            snapped = true;
        }
        let pj = clamp(at, 0.0, f32(DYE_T - 1u));
        let j0 = u32(floor(pj));
        let j1 = min(j0 + 1u, DYE_T - 1u);
        v = mix(load(slot, layer, i, j0), load(slot, layer, i, j1), pj - f32(j0));
        folded = true;
    }
    let reach = yield_reach(vec2<f32>(s, t), st).x;
    // The kneading reaches past the yield's edge ahead only, where the
    // pushed dough meets the old.
    var out = 1.0;
    if s > st.sx {
        out = KNEAD_OUT;
    }
    if !folded && reach < out * ZONE_REACH {
        // The push: the dough fetched from where the flow brought it.
        let back = knead_follow(vec2<f32>(s, t), st, -1.0);
        let fi = back.x / ds - 0.5;
        let fj = (back.y + 1.0) / dt - 0.5;
        v = fetch(slot, src_layer, fi, fj);
        // The kneading: evened out with its neighbours.
        let mk = 1.0 - smoothstep(0.5 * ZONE_REACH, out * ZONE_REACH, reach);
        let near = vec2<f32>(KNEAD_ALONG / ds, KNEAD_ACROSS / dt);
        let mean = 0.25 * (fetch(slot, src_layer, fi - near.x, fj) + fetch(slot, src_layer, fi + near.x, fj) + fetch(slot, src_layer, fi, fj - near.y) + fetch(slot, src_layer, fi, fj + near.y));
        let w = mk * mix(KNEAD_SHAKY, KNEAD_WELL, st.quality);
        v = v + (mean - v) * w;
    }
    // The new dough pressed in at the source, all along its way over the
    // step (never a row of discs): always all new.
    let core = knead_core(st);
    let inside = 1.0 - smoothstep(0.7 * core, core, segment(vec2<f32>(s, t), vec2<f32>(st.was_x, st.was_y), vec2<f32>(st.sx, st.sy)));
    v = mix(v, 1.0, inside);
    store(slot, st.dst_layer, i, j, v);
    if snapped {
        store(slot, 2u, i, j, cur);
    }
}

// A word's bit `k` over the step: come in at the source as it passes the
// bit's place, or moved by the folds or the push as the dough round it
// is.
fn bit_step(st: Step, k: u32) {
    if k >= st.specks + st.chips {
        return;
    }
    let at = st.slot * BITS_MAX + k;
    var b = bits[at];
    let h = bit_hash(k, st.seed);
    if b.x < 0.5 * UNBORN {
        var i = k;
        var n = st.specks;
        if k >= st.specks {
            i = k - st.specks;
            n = st.chips;
        }
        let place = (f32(i) + h.x) / f32(n) * st.long;
        if place <= st.was_x || place > st.sx {
            return;
        }
        let rho = knead_core(st) * sqrt(h.y);
        let way = 6.2831853 * h.z;
        let t = clamp(st.sy + rho * sin(way), -0.95, 0.95);
        bits[at] = vec4<f32>(st.sx + rho * cos(way), t, t, -1.0);
        return;
    }
    var folded = false;
    for (var f = 0u; f < 2u; f = f + 1u) {
        let fa = fold_at(b.x, f, st);
        if fa.x <= fa.y || fa.x <= 0.0 {
            continue;
        }
        if b.w != f32(f) {
            b = vec4<f32>(b.xyy, f32(f));
        }
        // Into one of the two layers its dough is laid into.
        let mid = fold_mid(b.x, f, st);
        var src = (b.z + 1.0) * 0.5;
        if f == 1u {
            src = 1.0 - src;
        }
        var dest = 1.0 - src * (1.0 - mid);
        if h4(vec2<i32>(i32(k), i32(f)), st.seed % 65521u).x < mid {
            dest = src * mid;
        }
        if f == 1u {
            dest = 1.0 - dest;
        }
        let to = dest * 2.0 - 1.0;
        b = vec4<f32>(b.x, clamp(b.z + (to - b.z) * fa.x * fa.z, -0.97, 0.97), b.zw);
        folded = true;
    }
    if !folded && yield_reach(b.xy, st).x < ZONE_REACH {
        let p = knead_follow(b.xy, st, 1.0);
        b = vec4<f32>(p.x, clamp(p.y, -0.97, 0.97), b.zw);
    }
    bits[at] = b;
}

// A word's grid emptied.
@compute @workgroup_size(64, 1, 1)
fn knead_clear(@builtin(global_invocation_id) id: vec3<u32>) {
    let st = rounds_in.steps[id.z];
    if id.x >= GRID_CELLS {
        return;
    }
    atomicStore(&grids[st.slot * GRID_CELLS + id.x], 0u);
}

// A word's bits put into its grid of square cells (`grid_along` of them
// along): each in its cell, packed with its own number and its place in
// the cell (a chip above a sparkle, then the higher number: the same bit
// wins every time where two share a cell).
@compute @workgroup_size(64, 1, 1)
fn knead_splat(@builtin(global_invocation_id) id: vec3<u32>) {
    let st = rounds_in.steps[id.z];
    let k = id.x;
    if k >= st.specks + st.chips {
        return;
    }
    let b = bits[st.slot * BITS_MAX + k];
    if b.x < 0.0 || b.x >= st.long {
        return;
    }
    let along = grid_along(st.long);
    let fs = clamp(b.x / st.long, 0.0, 0.99999) * f32(along);
    let ft = clamp((b.y + 1.0) * 0.5, 0.0, 0.99999) * f32(BITS_T);
    let ci = u32(fs);
    let cj = u32(ft);
    let sf = min(u32(fract(fs) * 512.0), 511u);
    let tf = clamp(u32(fract(ft) * 512.0), 1u, 511u);
    var chip = 0u;
    if k >= st.specks {
        chip = 1u;
    }
    let v = (chip << 31u) | (k << 18u) | (sf << 9u) | tf;
    atomicMax(&grids[st.slot * GRID_CELLS + cj * BITS_ALONG + ci], v);
}
