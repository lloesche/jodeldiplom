// The Gaussians drawn (after splats.wgsl's types and the view).

@group(0) @binding(1) var<storage, read> drawn: array<Proj>;
@group(0) @binding(2) var<storage, read> sorted: array<Pair>;

struct Splat {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) centre: vec2<f32>,
    @location(1) @interpolate(flat) conic: vec3<f32>,
    // Its colour and how opaque.
    @location(2) @interpolate(flat) colour: vec4<f32>,
    // How far ahead its middle is, metres.
    @location(3) @interpolate(flat) depth: f32,
    // How much of a sliver it is (none unless the view measures them,
    // `view.widen.y`).
    @location(4) @interpolate(flat) sliver: f32,
};

// What a pixel of a Gaussian lays under what is there: its colour
// premultiplied and its alpha; its depth times its alpha, how much of a
// sliver it is times its alpha, and its alpha.
struct Laid {
    @location(0) colour: vec4<f32>,
    @location(1) depth: vec4<f32>,
};

@vertex
fn vs(@builtin(vertex_index) corner: u32, @builtin(instance_index) n: u32) -> Splat {
    var out: Splat;
    let pair = sorted[n];
    let s = drawn[pair.value];
    out.centre = vec2<f32>(s.u, s.v);
    out.conic = vec3<f32>(s.ca, s.cb, s.cc);
    let rg = unpack2x16float(s.rg);
    let bo = unpack2x16float(s.bo);
    out.colour = vec4<f32>(rg, bo.x, bo.y);
    out.depth = bitcast<f32>(pair.key << KEY_SHIFT);
    out.sliver = 0.0;
    if view.widen.y > 0.0 {
        out.sliver = sliver_of(out.conic, view.widen.x);
    }
    if s.ext == 0u {
        // Not drawn: every corner in one place off the frame.
        out.pos = vec4<f32>(-2.0, -2.0, 0.0, 1.0);
        return out;
    }
    let ext = vec2<f32>(f32(s.ext & 0xffffu), f32(s.ext >> 16u));
    let k = vec2<f32>(f32(corner & 1u), f32(corner >> 1u)) * 2.0 - vec2<f32>(1.0);
    let pix = out.centre + k * ext;
    let size = vec2<f32>(view.size.xy);
    out.pos = vec4<f32>(pix.x / size.x * 2.0 - 1.0, 1.0 - pix.y / size.y * 2.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs(s: Splat) -> Laid {
    let d = s.pos.xy - s.centre;
    let power = -0.5 * (s.conic.x * d.x * d.x + s.conic.z * d.y * d.y) - s.conic.y * d.x * d.y;
    if power > 0.0 {
        discard;
    }
    let alpha = min(0.99, s.colour.a * exp(max(power, -80.0)));
    if alpha < FAINTEST {
        discard;
    }
    return Laid(vec4<f32>(s.colour.rgb * alpha, alpha), vec4<f32>(s.depth * alpha, s.sliver * alpha, 0.0, alpha));
}
