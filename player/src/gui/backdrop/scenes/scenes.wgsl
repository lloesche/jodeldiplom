// Karaoke's backdrop showing a story scene: one full-screen triangle into
// the backdrop's texture, filling it.
//
// A scene drawn from its Gaussians (`fs_splats`) reads their texture,
// enlarged by the beat round its middle, laid over the picture (read round
// the camera's middle at its zoom, `scene_view`: only where they leave a
// hole, or blurred far away: the sky, `skybox.rs`), in sRGB's encoding as
// both were made; then the far corners' faint
// shade, and the scene shown as it is, graded by the theme, the lift added
// as light (`finish`).
//
// A scene drawn as its picture alone (`fs`: the Story tab's viewer while
// its Gaussians are read) reads the picture so; black past its edge
// (`within`: only the Story tab's camera moved out sees there); the same
// shade and finish. Colours are linear light until they are shown;
// `LINEAR` (set as the pipeline is made) says whether the texture takes
// them so.

struct Scene {
    // The window's extent in the picture at zoom 1, the middle seen.
    view: vec4<f32>,
    // The zoom; unused.
    cam: vec4<f32>,
    // The theme's grade: its tint, how much of its colour a pixel keeps.
    tint: vec4<f32>,
    // The theme's grade: its contrast, how bright; the lift; unused.
    curve: vec4<f32>,
    // Drawn from its Gaussians: the share of their texture the window
    // shows; how far their holes show magenta (the Story tab's); how far
    // the quality's marks tint bad pixels orange (the Story tab's);
    // unused.
    splat: vec4<f32>,
    // The picture blurred far away under the Gaussians' holes: the middle
    // seen, the share of it the window sees (0: none, the picture as it
    // is under them).
    sky: vec4<f32>,
};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var soft: sampler;
// The Gaussians drawn: their colour premultiplied, what they cover.
@group(0) @binding(3) var splats: texture_2d<f32>;
// The quality's marks: how bad each pixel is (red), the whole picture at
// zoom 1 as the Story tab's viewer frames it (`quality.rs`).
@group(0) @binding(4) var marks: texture_2d<f32>;

@fragment
fn fs(o: Out) -> @location(0) vec4<f32> {
    let uv = scene_view(o.uv, scene.view.xy, scene.view.zw, scene.cam.x);
    let col = textureSample(picture, soft, uv).rgb * within(uv);
    let shaded = col * vignette(o.uv.x, o.uv.y);
    return vec4<f32>(finish(shaded, scene.tint, scene.curve, o.pos.xy), 1.0);
}

// The picture blurred round `uv` (its shares): taps on a disc SKY_BLUR of
// its width across (a sunflower's), read from the level whose texels are
// about as far apart as the taps; past its edge its edge's colours.
fn sky_blur(uv: vec2<f32>) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(picture, 0));
    let lod = max(log2(dims.x * SKY_BLUR / 6.0), 0.0);
    let shape = vec2<f32>(1.0, dims.x / max(dims.y, 1.0));
    var sum = vec3<f32>(0.0);
    for (var i = 0; i < SKY_TAPS; i = i + 1) {
        let r = SKY_BLUR * sqrt((f32(i) + 0.5) / f32(SKY_TAPS));
        let a = f32(i) * 2.39996;
        let at = clamp(uv + r * vec2<f32>(cos(a), sin(a)) * shape, vec2<f32>(0.0), vec2<f32>(1.0));
        sum = sum + textureSampleLevel(picture, soft, at, lod).rgb;
    }
    return sum / f32(SKY_TAPS);
}

@fragment
fn fs_splats(o: Out) -> @location(0) vec4<f32> {
    let uv = scene_view(o.uv, scene.view.xy, scene.view.zw, scene.cam.x);
    let near = encode3(textureSample(picture, soft, uv).rgb) * within(uv);
    let s = textureSample(splats, soft, (o.uv - vec2<f32>(0.5)) * scene.splat.x + vec2<f32>(0.5));
    let open = 1.0 - clamp(s.a, 0.0, 1.0);
    // Where they leave a hole, the picture blurred far away instead: read
    // only there (its taps cost nothing where the Gaussians cover).
    var seen = near;
    if scene.sky.z > 0.0 && open > SKY_FROM {
        seen = encode3(sky_blur(scene.sky.xy + (o.uv - vec2<f32>(0.5)) * scene.sky.zw));
    }
    // The Story tab shows where they leave a hole in magenta (splat.y).
    let under = mix(seen, vec3<f32>(1.0, 0.0, 1.0), scene.splat.y);
    var col = decode3(s.rgb + open * under);
    // The Story tab tints the bad pixels orange (splat.z).
    if scene.splat.z > 0.0 {
        let bad = textureSample(marks, soft, o.uv).r;
        col = mix(col, vec3<f32>(1.0, 0.3, 0.0), QUALITY_TINT * bad * scene.splat.z);
    }
    let shaded = col * vignette(o.uv.x, o.uv.y);
    return vec4<f32>(finish(shaded, scene.tint, scene.curve, o.pos.xy), 1.0);
}
