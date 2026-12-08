// Karaoke's backdrop showing a story scene: one full-screen triangle into
// the backdrop's texture, filling it. The picture is read round the
// camera's middle at its zoom (`scene_view`), each point moved a little by
// its nearness against the sway's slide (`shift`: the shape's red, read
// blurred at the camera's level so a step of depth bends the picture
// gently, never tears it); black past its edge (`within`: only the Story
// tab's camera moved out sees there). Then the far corners' faint shade, and the
// picture shown as it is, graded by the theme, the lift added as light
// (`finish`). Colours are linear light until they are shown;
// `LINEAR` (set as the pipeline is made) says whether the texture takes
// them so.
//
// A scene drawn from its Gaussians (`fs_splats`) reads their texture
// instead, enlarged by the beat round its middle, laid over the picture
// (read at the same zoom, unmoved: only where they leave a hole), in sRGB's
// encoding as both were made; then the same shade and finish.

struct Scene {
    // The window's extent in the picture at zoom 1, the middle seen.
    view: vec4<f32>,
    // The zoom, the level the nearness is read at, the slide.
    cam: vec4<f32>,
    // The theme's grade: its tint, how much of its colour a pixel keeps.
    tint: vec4<f32>,
    // The theme's grade: its contrast, how bright; the lift; unused.
    curve: vec4<f32>,
    // Drawn from its Gaussians: the share of their texture the window
    // shows; how far their holes show magenta (the Story tab's); unused.
    splat: vec4<f32>,
};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var shape: texture_2d<f32>;
@group(0) @binding(3) var soft: sampler;
// The Gaussians drawn: their colour premultiplied, what they cover.
@group(0) @binding(4) var splats: texture_2d<f32>;

@fragment
fn fs(o: Out) -> @location(0) vec4<f32> {
    let uv = scene_view(o.uv, scene.view.xy, scene.view.zw, scene.cam.x);
    let near = textureSampleLevel(shape, soft, uv, scene.cam.y).r;
    let col = textureSample(picture, soft, shift(uv, near, scene.cam.zw)).rgb * within(uv);
    let shaded = col * vignette(o.uv.x, o.uv.y);
    return vec4<f32>(finish(shaded, scene.tint, scene.curve, o.pos.xy), 1.0);
}

@fragment
fn fs_splats(o: Out) -> @location(0) vec4<f32> {
    let uv = scene_view(o.uv, scene.view.xy, scene.view.zw, scene.cam.x);
    // The Story tab shows where they leave a hole in magenta (splat.y).
    let under = mix(encode3(textureSample(picture, soft, uv).rgb) * within(uv), vec3<f32>(1.0, 0.0, 1.0), scene.splat.y);
    let s = textureSample(splats, soft, (o.uv - vec2<f32>(0.5)) * scene.splat.x + vec2<f32>(0.5));
    let col = decode3(s.rgb + (1.0 - clamp(s.a, 0.0, 1.0)) * under);
    let shaded = col * vignette(o.uv.x, o.uv.y);
    return vec4<f32>(finish(shaded, scene.tint, scene.curve, o.pos.xy), 1.0);
}