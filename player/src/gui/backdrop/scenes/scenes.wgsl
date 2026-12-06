// Karaoke's backdrop showing a story scene: one full-screen triangle into
// the backdrop's texture, filling it. The picture is read round the
// camera's middle at its zoom (`scene_view`), each point moved a little by
// its nearness against the camera's slide (`shift`: the shape's red, read
// blurred at the camera's level so a step of depth bends the picture
// gently, never tears it). Then the far corners' faint shade, and the
// picture shown as it is, graded by the theme, the lift added as light
// (`finish`). Colours are linear light until they are shown;
// `LINEAR` (set as the pipeline is made) says whether the texture takes
// them so.

struct Scene {
    // The window's extent in the picture at zoom 1, the middle seen.
    view: vec4<f32>,
    // The zoom, the level the nearness is read at, the slide.
    cam: vec4<f32>,
    // The theme's grade: its tint, how much of its colour a pixel keeps.
    tint: vec4<f32>,
    // The theme's grade: its contrast, how bright; the lift; unused.
    curve: vec4<f32>,
};

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var picture: texture_2d<f32>;
@group(0) @binding(2) var shape: texture_2d<f32>;
@group(0) @binding(3) var soft: sampler;

@fragment
fn fs(o: Out) -> @location(0) vec4<f32> {
    let uv = scene_view(o.uv, scene.view.xy, scene.view.zw, scene.cam.x);
    let near = textureSampleLevel(shape, soft, uv, scene.cam.y).r;
    let col = textureSample(picture, soft, shift(uv, near, scene.cam.zw)).rgb;
    let shaded = col * vignette(o.uv.x, o.uv.y);
    return vec4<f32>(finish(shaded, scene.tint, scene.curve, o.pos.xy), 1.0);
}
