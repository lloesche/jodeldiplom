// A scene's Gaussians drawn by a camera into a texture of their own.
//
// `project`: each Gaussian's middle moved into the camera; its 3D
// covariance projected to the picture (the EWA splatting of 3D Gaussian
// splatting: the projection's Jacobian at the middle, kept within a little
// past the frame), widened (`view.widen`: about a third of a pixel at the
// resolution they were made at) so none is thinner than a pixel there;
// its box: as far as it shows at all (its alpha 1/255 or more); its depth
// as the sort's key, or no key for one behind the camera, too faint or off
// the frame.
//
// `vs` and `fs`: after the depth sort, nearest first, a quad a Gaussian
// over its box, each pixel's alpha the Gaussian's there (at most 0.99, none
// under 1/255), laid under what is there already: the texture holds the
// colour so far premultiplied and how much is covered, so a Gaussian adds
// its colour times its alpha times what still shows through, as the
// front-to-back blend of 3D Gaussian splatting does. Alongside, a second
// texture sums each Gaussian's depth (read back from its sort key) the
// same way, so that over what they cover it holds their depth weighted by
// how much each shows: one over the other, the depth of the surface seen
// (`depth.wgsl` divides it out). Where the view measures the frame's
// quality (`widen.y`), its second channel sums how much of a sliver each
// Gaussian is the same way (`quality`'s `sliver_of`): the share of what a
// pixel shows that slivers draw.

struct View {
    // The scene to camera turn, a row each, the move in the fourth.
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    // The focal lengths and the middle, pixels.
    k: vec4<f32>,
    // The texture's width and height, how many Gaussians; unused.
    size: vec4<u32>,
    // What every Gaussian is widened by, pixels squared; whether the
    // draw measures how much of a sliver each is (1, else 0: `quality`);
    // the least spread a sliver is measured against, pixels squared;
    // unused.
    widen: vec4<f32>,
};

struct Gauss {
    mx: f32,
    my: f32,
    mz: f32,
    // The covariance: xx, xy, xz, yy, yz, zz.
    c0: f32,
    c1: f32,
    c2: f32,
    c3: f32,
    c4: f32,
    c5: f32,
    opacity: f32,
    // Red and green, blue and nothing, as half floats.
    rg: u32,
    b: u32,
};

struct Proj {
    // Where its middle is, pixels.
    u: f32,
    v: f32,
    // Its conic: the projected covariance's inverse (xx, xy, yy).
    ca: f32,
    cb: f32,
    cc: f32,
    // Its box's half width and half height, pixels (none: not drawn).
    ext: u32,
    // Red and green, blue and how opaque, as half floats.
    rg: u32,
    bo: u32,
};

struct Pair {
    key: u32,
    value: u32,
};

@group(0) @binding(0) var<uniform> view: View;

// The faintest alpha drawn.
const FAINTEST: f32 = 0.003921569;
// A depth's key: its float's bits, the lowest eight dropped (so a key
// shifted back is the depth to within a 30 000th).
const KEY_SHIFT: u32 = 8u;
