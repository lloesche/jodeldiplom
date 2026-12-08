// Flash attention (an online softmax over tiles of keys, the scores never
// stored) over heads of up to 128 values. The numbers (`attention::NUMBERS`),
// for every attention kernel (this one on f32 multiply-adds,
// `attention_coop.wgsl` and `attention8.wgsl` on cooperative matrices):
// the queries and keys, the heads, the query heads a key head serves,
// where the queries, keys, values and output start, the output's stride
// (its rows a query each), the scale's bits, 1 for causal, the keys that
// count (those from it on are left out), the dispatch's first block of
// queries (a dispatch cut into slices), then the layout: value i of head h
// of query t lies at the queries' start + h · `fa_q_head()` + t ·
// `fa_q_row()` + i, of key t at the keys' (or values') start + h ·
// `fa_kv_head()` + t · `fa_kv_row()` + i, and is written at the output's
// start + t · its stride + h · `fa_out_head()` + i; a head holds
// `fa_width()` values (a multiple of 4), the rest of its 128 read as zeros
// and never written, which changes neither a score nor a value.
//
// The program's tail reads four values from a place of the queries'
// buffer (`fa_src4`) and of the keys' and values' (`fa_kv4`), and writes
// one (`fa_put`).
//
// Here a workgroup takes 64 queries of a head, two invocations a query,
// each with half of the head (64 values) in registers; keys come 16 at a
// time, each half's dot product shared through workgroup memory.

// Vector `j` (values 4·j..) of head `h` of query `t`, of key `t` and of
// value `t` (a key head's).
fn fa_query4(h: u32, t: u32, j: u32) -> vec4<f32> {
    if (4u * j >= fa_width()) {
        return vec4<f32>(0.0);
    }
    return fa_src4(fa_q_at() + h * fa_q_head() + t * fa_q_row() + 4u * j);
}

fn fa_key4(h: u32, t: u32, j: u32) -> vec4<f32> {
    if (4u * j >= fa_width()) {
        return vec4<f32>(0.0);
    }
    return fa_kv4(fa_k_at() + h * fa_kv_head() + t * fa_kv_row() + 4u * j);
}

fn fa_value4(h: u32, t: u32, j: u32) -> vec4<f32> {
    if (4u * j >= fa_width()) {
        return vec4<f32>(0.0);
    }
    return fa_kv4(fa_v_at() + h * fa_kv_head() + t * fa_kv_row() + 4u * j);
}

// Value `i` of head `h` of query `t`'s output written (where the head has
// it).
fn fa_out_put(h: u32, t: u32, i: u32, v: f32) {
    if (i < fa_width()) {
        fa_put(fa_out_at() + t * fa_out_ld() + h * fa_out_head() + i, v);
    }
}

// Vector `j` of it.
fn fa_out_put4(h: u32, t: u32, j: u32, v: vec4<f32>) {
    fa_out_put(h, t, 4u * j, v.x);
    fa_out_put(h, t, 4u * j + 1u, v.y);
    fa_out_put(h, t, 4u * j + 2u, v.z);
    fa_out_put(h, t, 4u * j + 3u, v.w);
}

var<workgroup> fa_k: array<vec4<f32>, 512>;
var<workgroup> fa_v: array<vec4<f32>, 512>;
var<workgroup> fa_s: array<f32, 2048>;

// Half `half` (64 values) of head `h` of query `t`.
fn fa_query_half(h: u32, t: u32, half: u32) -> H64 {
    let j = half * 16u;
    return H64(fa_query4(h, t, j), fa_query4(h, t, j + 1u), fa_query4(h, t, j + 2u), fa_query4(h, t, j + 3u), fa_query4(h, t, j + 4u), fa_query4(h, t, j + 5u), fa_query4(h, t, j + 6u), fa_query4(h, t, j + 7u), fa_query4(h, t, j + 8u), fa_query4(h, t, j + 9u), fa_query4(h, t, j + 10u), fa_query4(h, t, j + 11u), fa_query4(h, t, j + 12u), fa_query4(h, t, j + 13u), fa_query4(h, t, j + 14u), fa_query4(h, t, j + 15u));
}

fn fa_kh(at: u32) -> H64 {
    return H64(fa_k[at], fa_k[at + 1u], fa_k[at + 2u], fa_k[at + 3u], fa_k[at + 4u], fa_k[at + 5u], fa_k[at + 6u], fa_k[at + 7u], fa_k[at + 8u], fa_k[at + 9u], fa_k[at + 10u], fa_k[at + 11u], fa_k[at + 12u], fa_k[at + 13u], fa_k[at + 14u], fa_k[at + 15u]);
}

fn fa_vh(at: u32) -> H64 {
    return H64(fa_v[at], fa_v[at + 1u], fa_v[at + 2u], fa_v[at + 3u], fa_v[at + 4u], fa_v[at + 5u], fa_v[at + 6u], fa_v[at + 7u], fa_v[at + 8u], fa_v[at + 9u], fa_v[at + 10u], fa_v[at + 11u], fa_v[at + 12u], fa_v[at + 13u], fa_v[at + 14u], fa_v[at + 15u]);
}

// Whether query `q` sees key `k`.
fn fa_sees(q: u32, k: u32) -> bool {
    return k < fa_counted() && (fa_causal() == 0u || k <= q);
}

@compute @workgroup_size(128)
fn attention(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    attention_f32(wg, li);
}

fn attention_f32(wg: vec3<u32>, li: u32) {
    let h = wg.y;
    let kvh = h / fa_group();
    let query = (wg.x + fa_x0()) * 64u + li / 2u;
    let half = li % 2u;
    let live = query < fa_queries();
    var q = h64_zero();
    if (live) {
        q = h64_scale(fa_query_half(h, query, half), bitcast<f32>(fa_scale()));
    }
    var o = h64_zero();
    var best = -1.0e30;
    var total = 0.0;
    let tiles = (fa_keys() + 15u) / 16u;
    for (var t = 0u; t < tiles; t++) {
        workgroupBarrier();
        for (var j = 0u; j < 4u; j++) {
            let e = li + 128u * j;
            let key = t * 16u + e / 32u;
            var kv = vec4<f32>(0.0);
            var vv = vec4<f32>(0.0);
            if (key < fa_keys()) {
                kv = fa_key4(kvh, key, e % 32u);
                vv = fa_value4(kvh, key, e % 32u);
            }
            fa_k[e] = kv;
            fa_v[e] = vv;
        }
        workgroupBarrier();
        for (var j = 0u; j < 16u; j++) {
            fa_s[li * 16u + j] = h64_dot(q, fa_kh(j * 32u + half * 16u));
        }
        workgroupBarrier();
        let mine = li * 16u;
        let other = (li ^ 1u) * 16u;
        var top = best;
        for (var j = 0u; j < 16u; j++) {
            if (fa_sees(query, t * 16u + j)) {
                top = max(top, fa_s[mine + j] + fa_s[other + j]);
            }
        }
        let fade = exp_held(best - top);
        o = h64_scale(o, fade);
        total *= fade;
        best = top;
        for (var j = 0u; j < 16u; j++) {
            if (fa_sees(query, t * 16u + j)) {
                let e = exp_held(fa_s[mine + j] + fa_s[other + j] - best);
                total += e;
                o = h64_add(o, e, fa_vh(j * 32u + half * 16u));
            }
        }
    }
    if (!live) {
        return;
    }
    o = h64_div(o, total);
    let j = half * 16u;
    fa_out_put4(h, query, j, o.v0); fa_out_put4(h, query, j + 1u, o.v1);
    fa_out_put4(h, query, j + 2u, o.v2); fa_out_put4(h, query, j + 3u, o.v3);
    fa_out_put4(h, query, j + 4u, o.v4); fa_out_put4(h, query, j + 5u, o.v5);
    fa_out_put4(h, query, j + 6u, o.v6); fa_out_put4(h, query, j + 7u, o.v7);
    fa_out_put4(h, query, j + 8u, o.v8); fa_out_put4(h, query, j + 9u, o.v9);
    fa_out_put4(h, query, j + 10u, o.v10); fa_out_put4(h, query, j + 11u, o.v11);
    fa_out_put4(h, query, j + 12u, o.v12); fa_out_put4(h, query, j + 13u, o.v13);
    fa_out_put4(h, query, j + 14u, o.v14); fa_out_put4(h, query, j + 15u, o.v15);
}
