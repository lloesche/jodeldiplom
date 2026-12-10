// A frame's quality summed up (after `quality`'s constants and maths): each
// pixel of the Gaussians' sums (`sums`: the depth's, how much of a sliver,
// what they cover) and their depth (`depth`) judged bad as `quality_bad`
// has it, what it shows looked up in the picture's own camera's depth
// (`rest`: whether that camera saw it, or something nearer hid it); its bad
// share into `marks` (the Story tab tints by it); weighed toward the
// frame's middle and its subjects (`quality_weight`), a workgroup's pixels
// added up into its part of `parts` (the weighed bad, the weights), the
// parts added up on the processor.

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
};

@group(0) @binding(0) var<uniform> weigh: Weigh;
@group(0) @binding(1) var sums: texture_2d<f32>;
@group(0) @binding(2) var depth: texture_2d<f32>;
@group(0) @binding(3) var rest: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> parts: array<vec2<f32>>;
@group(0) @binding(5) var marks: texture_storage_2d<rgba8unorm, write>;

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

// Whether the surface the pixel `at` shows `d` metres ahead was never
// shown by the picture's own camera (1, else 0): off its frame, or
// further than [`EXPOSED_DEPTH`] behind the farthest it saw about there
// (a texel each way: an edge's blend never counts).
fn exposed(at: vec2<f32>, d: f32) -> f32 {
    let n = weigh.now;
    let c = vec3<f32>((at.x - n.k.z) / n.k.x * d, (at.y - n.k.w) / n.k.y * d, d) - vec3<f32>(n.r0.w, n.r1.w, n.r2.w);
    // Back from the camera: its turn's rows are its axes in the scene.
    let p = c.x * n.r0.xyz + c.y * n.r1.xyz + c.z * n.r2.xyz;
    let r = weigh.rest;
    let q = vec3<f32>(dot(r.r0.xyz, p) + r.r0.w, dot(r.r1.xyz, p) + r.r1.w, dot(r.r2.xyz, p) + r.r2.w);
    if q.z <= 1e-3 {
        return 0.0;
    }
    let uv = vec2<f32>(r.k.x * q.x / q.z + r.k.z, r.k.y * q.y / q.z + r.k.w);
    let size = vec2<i32>(textureDimensions(rest));
    let t = vec2<i32>(floor(uv));
    if t.x < 0 || t.y < 0 || t.x >= size.x || t.y >= size.y {
        return 0.0;
    }
    var far = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let s = clamp(t + vec2<i32>(dx, dy), vec2<i32>(0), size - vec2<i32>(1));
            far = max(far, textureLoad(rest, s, 0).r);
        }
    }
    return select(0.0, 1.0, q.z > far * (1.0 + EXPOSED_DEPTH));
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
        let s = textureLoad(sums, at, 0);
        let d = textureLoad(depth, at, 0).r;
        var shown = 0.0;
        if d > 0.0 {
            shown = exposed(vec2<f32>(id.xy) + vec2<f32>(0.5), d);
        }
        let bad = quality_bad(s, shown);
        textureStore(marks, at, vec4<f32>(bad, 0.0, 0.0, 1.0));
        let p = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / vec2<f32>(weigh.size.xy);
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
