// The Gaussians' depth made from what their draw summed (`draw.wgsl`):
// one triangle over the depth's texture, each pixel the summed depth over
// how much is covered, metres ahead of the camera; 0 where nothing is.

@group(0) @binding(0) var sums: texture_2d<f32>;

// The least covered a pixel's depth is made for.
const COVERED: f32 = 0.001;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let s = textureLoad(sums, vec2<i32>(pos.xy), 0);
    let depth = select(0.0, s.r / max(s.a, COVERED), s.a >= COVERED);
    return vec4<f32>(depth, 0.0, 0.0, 1.0);
}
