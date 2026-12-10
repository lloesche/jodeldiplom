// A frame's quality summed up (after `quality`'s constants and maths): each
// pixel of the Gaussians' sums (`sums`: the depth's, how much of a sliver,
// what they cover), their depth (`depth`) and colour (`colour`) judged bad
// as `quality_bad` has it: what it shows looked up in the picture's own
// camera's depth and colour (`rest`, `rest_colour`: whether that camera saw
// it, and how far its colour changed), where it is thin how much the
// blurred picture behind misses there (`quality_detail`); its bad share
// into `marks` (the Story tab tints by it); weighed (`quality_weight`), a
// workgroup's pixels added up into its part of `parts` (the weighed bad,
// the weights), the parts added up on the processor.

// A camera: the scene to camera turn, a row each, the move in the fourth;
// the focal lengths and the middle, pixels.
struct Lens {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    k: vec4<f32>,
};

struct Weigh {
    // The frame's width and height, how many subjects; unused.
    size: vec4<u32>,
    // Each subject where the frame shows it (its shares), and whether it
    // shows (1, else 0); unused.
    subjects: array<vec4<f32>, 4>,
    // The frame's camera, and the picture's own.
    now: Lens,
    rest: Lens,
    // Where the picture behind the Gaussians shows: its middle (shares),
    // its zoom; the middle depth the camera turns about, metres.
    flat: vec4<f32>,
};

@group(0) @binding(0) var<uniform> weigh: Weigh;
@group(0) @binding(1) var sums: texture_2d<f32>;
@group(0) @binding(2) var depth: texture_2d<f32>;
@group(0) @binding(3) var rest: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> parts: array<vec2<f32>>;
@group(0) @binding(5) var marks: texture_storage_2d<rgba8unorm, write>;
// The colour drawn (premultiplied), and the picture's own camera's.
@group(0) @binding(6) var colour: texture_2d<f32>;
@group(0) @binding(7) var rest_colour: texture_2d<f32>;

var<workgroup> held: array<vec2<f32>, 256>;

// How much the pixel at `p` (the frame's shares) weighs: one, more toward
// the middle and more again toward each subject.
fn quality_weight(p: vec2<f32>) -> f32 {
    let m = p - vec2<f32>(0.5);
    var w = 1.0 + MIDDLE_WEIGHT * exp(-dot(m, m) / (2.0 * MIDDLE_SPREAD * MIDDLE_SPREAD));
    for (var i = 0u; i < min(weigh.size.z, 4u); i = i + 1u) {
        let s = weigh.subjects[i];
        let d = p - s.xy;
        w = w + s.z * SUBJECT_WEIGHT * exp(-dot(d, d) / (2.0 * SUBJECT_SPREAD * SUBJECT_SPREAD));
    }
    return w;
}

// A premultiplied colour as seen (none covering: black).
fn quality_unmixed(c: vec4<f32>) -> vec3<f32> {
    return c.rgb / max(c.a, 1e-3);
}

// The picture's own camera's colour at texel `t` (held to its frame).
fn quality_rest_at(t: vec2<i32>) -> vec3<f32> {
    let size = vec2<i32>(textureDimensions(rest_colour));
    return quality_unmixed(textureLoad(rest_colour, clamp(t, vec2<i32>(0), size - vec2<i32>(1)), 0));
}

// How much of the picture the blurred backdrop misses about the frame's
// share `p` (where the picture behind shows it, as the picture's own camera
// drew it): its colour (a few texels') against its blur over [`HOLE_BLUR`]
// of its width (as the backdrop's), the most of any channel; from
// [`DETAIL_FROM`] to [`DETAIL_TO`] wholly.
fn quality_detail(p: vec2<f32>) -> f32 {
    let size = vec2<f32>(textureDimensions(rest_colour));
    let uv = weigh.flat.xy + (p - vec2<f32>(0.5)) / max(weigh.flat.z, 1e-3);
    let t = vec2<i32>(floor(clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * size));
    var here = vec3<f32>(0.0);
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            here = here + quality_rest_at(t + 2 * vec2<i32>(dx, dy));
        }
    }
    here = here / 9.0;
    var blur = vec3<f32>(0.0);
    for (var i = 0; i < HOLE_TAPS; i = i + 1) {
        let r = HOLE_BLUR * size.x * sqrt((f32(i) + 0.5) / f32(HOLE_TAPS));
        let a = f32(i) * 2.39996;
        blur = blur + quality_rest_at(t + vec2<i32>(round(r * vec2<f32>(cos(a), sin(a)))));
    }
    let e = abs(here - blur / f32(HOLE_TAPS));
    return smoothstep(DETAIL_FROM, DETAIL_TO, max(e.r, max(e.g, e.b)));
}

// What the surface the pixel `at` shows `d` metres ahead (its colour
// `seen`) is to the picture's own camera: whether it never showed it (x:
// 1, else 0), further than [`EXPOSED_DEPTH`] behind the farthest it saw
// about there (a texel each way: an edge's blend never counts); else how
// far its colour is from the nearest it saw about there (y, from
// [`CHANGE_FROM`] to [`CHANGE_TO`] wholly: blobs, smears and ghosts the
// picture never had); and, nearer than the middle depth the camera turns
// about, how far it moved on the screen from where the picture showed it
// (z: the frame's width's share, from [`PARALLAX_FROM`] to
// [`PARALLAX_TO`] wholly: near things sweeping across). Off its frame:
// neither (the cover tells).
fn quality_seen(at: vec2<f32>, d: f32, seen: vec3<f32>) -> vec3<f32> {
    let n = weigh.now;
    let c = vec3<f32>((at.x - n.k.z) / n.k.x * d, (at.y - n.k.w) / n.k.y * d, d) - vec3<f32>(n.r0.w, n.r1.w, n.r2.w);
    // Back from the camera: its turn's rows are its axes in the scene.
    let p = c.x * n.r0.xyz + c.y * n.r1.xyz + c.z * n.r2.xyz;
    let r = weigh.rest;
    let q = vec3<f32>(dot(r.r0.xyz, p) + r.r0.w, dot(r.r1.xyz, p) + r.r1.w, dot(r.r2.xyz, p) + r.r2.w);
    if q.z <= 1e-3 {
        return vec3<f32>(0.0);
    }
    let uv = vec2<f32>(r.k.x * q.x / q.z + r.k.z, r.k.y * q.y / q.z + r.k.w);
    let size = vec2<i32>(textureDimensions(rest));
    let t = vec2<i32>(floor(uv));
    if t.x < 0 || t.y < 0 || t.x >= size.x || t.y >= size.y {
        return vec3<f32>(0.0);
    }
    var parallax = 0.0;
    if q.z < weigh.flat.w {
        parallax = smoothstep(PARALLAX_FROM, PARALLAX_TO, length(uv - at) / f32(weigh.size.x));
    }
    var far = 0.0;
    var near = 1e9;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let s = clamp(t + vec2<i32>(dx, dy), vec2<i32>(0), size - vec2<i32>(1));
            far = max(far, textureLoad(rest, s, 0).r);
            let e = abs(quality_unmixed(textureLoad(rest_colour, s, 0)) - seen);
            near = min(near, max(e.r, max(e.g, e.b)));
        }
    }
    if q.z > far * (1.0 + EXPOSED_DEPTH) {
        return vec3<f32>(1.0, quality_unlike(t, q.z, seen), parallax);
    }
    return vec3<f32>(0.0, smoothstep(CHANGE_FROM, CHANGE_TO, near), parallax);
}

// How unlike what the picture's own camera saw about texel `t` as far as
// `z` metres or further (what it saw of the surface around one it never
// showed) the colour `seen` is: its nearest colour among taps on a disc
// [`GHOST_REACH`] of the width across, from [`CHANGE_FROM`] to
// [`CHANGE_TO`] wholly unlike (a ghost of what hid it, a smear); 1 where it
// saw none that far about there.
fn quality_unlike(t: vec2<i32>, z: f32, seen: vec3<f32>) -> f32 {
    let size = vec2<i32>(textureDimensions(rest));
    var nearest = 1e9;
    for (var i = 0; i < GHOST_TAPS; i = i + 1) {
        let r = GHOST_REACH * f32(size.x) * sqrt((f32(i) + 0.5) / f32(GHOST_TAPS));
        let a = f32(i) * 2.39996;
        let s = t + vec2<i32>(round(r * vec2<f32>(cos(a), sin(a))));
        if s.x < 0 || s.y < 0 || s.x >= size.x || s.y >= size.y {
            continue;
        }
        if textureLoad(rest, s, 0).r < z * (1.0 - EXPOSED_DEPTH) {
            continue;
        }
        let e = abs(quality_unmixed(textureLoad(rest_colour, s, 0)) - seen);
        nearest = min(nearest, max(e.r, max(e.g, e.b)));
    }
    return smoothstep(CHANGE_FROM, CHANGE_TO, nearest);
}

@compute @workgroup_size(16, 16)
fn reduce(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    var v = vec2<f32>(0.0);
    if id.x < weigh.size.x && id.y < weigh.size.y {
        let at = vec2<i32>(id.xy);
        let p = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(weigh.size.xy);
        let s = textureLoad(sums, at, 0);
        let d = textureLoad(depth, at, 0).r;
        var seen = vec3<f32>(0.0);
        if d > 0.0 {
            let c = quality_unmixed(textureLoad(colour, at, 0));
            seen = quality_seen(vec2<f32>(id.xy) + vec2<f32>(0.5), d, c);
        }
        // What a hole costs: only where one is.
        var detail = 0.0;
        if s.a < FULL_COVER {
            detail = quality_detail(p);
        }
        // A hole at the frame's edge is the scene running out.
        let rim = min(min(p.x, 1.0 - p.x), min(p.y, 1.0 - p.y));
        let edge = 1.0 + EDGE_WEIGHT * (1.0 - smoothstep(0.0, EDGE_REACH, rim));
        let bad = quality_bad(s, seen, detail, edge);
        // Beside the whole, its parts (for looking into the measure): the
        // hole's cost, the exposed's, the change's.
        let cover = clamp(s.a, 0.0, 1.0);
        let thin = 1.0 - smoothstep(HOLLOW, FULL_COVER, cover);
        let parts_of = vec3<f32>(
            min(thin * HOLE_WEIGHT * edge * mix(HOLE_FLOOR, 1.0, detail), 1.0),
            mix(EXPOSED_WEIGHT, GHOST_WEIGHT, seen.y) * seen.x * cover,
            CHANGE_WEIGHT * seen.y * (1.0 - seen.x) * cover,
        );
        textureStore(marks, at, vec4<f32>(bad, parts_of.x, parts_of.y + PARALLAX_WEIGHT * seen.z * cover, parts_of.z));
        let w = quality_weight(p);
        v = vec2<f32>(w * bad, w);
    }
    held[li] = v;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if li < stride {
            held[li] = held[li] + held[li + stride];
        }
        workgroupBarrier();
    }
    if li == 0u {
        parts[group.y * groups.x + group.x] = held[0];
    }
}
