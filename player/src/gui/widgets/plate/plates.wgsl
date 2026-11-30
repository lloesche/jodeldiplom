// The menus' felt and clay, one instanced draw a widget's plates: each
// instance a rounded piece of felt or clay (or the window's felt ground),
// unpacked into the material's `PieceIn` (`surface.wgsl`, over the shapes
// of `shape.wgsl`), its normal from the slope of its height. Everything is
// in the window's pixels; the colours come per instance from the theme's
// dress, linear.

@group(0) @binding(0) var felt_tex: texture_2d<f32>;
@group(0) @binding(1) var clay_tex: texture_2d<f32>;
@group(0) @binding(2) var tiled: sampler;

struct In {
    @location(0) rect: vec4<f32>,   // the body: x, y, width, height
    @location(1) frame: vec4<f32>,  // the draw's viewport: x, y, width, height
    @location(2) shape: vec4<f32>,  // corners, kind, seed, height (+ raised, - recessed)
    @location(3) fill: vec4<f32>,   // its colour, how much of it shows
    @location(4) thread: vec4<f32>, // the stitches' thread (none at 0)
    @location(5) glow: vec4<f32>,   // the glow round it, how strong
    @location(6) shade: vec4<f32>,  // the shade it casts, how dark
    @location(7) fall: vec4<f32>,   // the shade's blur and drop, pixels a point, the margin
    @location(8) hand: vec4<f32>,   // wobble, rolled edge, thumb's dent, stitches' inset
    @location(9) extra: vec4<f32>,  // light out linear, how fuzzy the edge, light given off
};

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) p: vec2<f32>,
    @location(1) @interpolate(flat) rect: vec4<f32>,
    @location(2) @interpolate(flat) shape: vec4<f32>,
    @location(3) @interpolate(flat) fill: vec4<f32>,
    @location(4) @interpolate(flat) thread: vec4<f32>,
    @location(5) @interpolate(flat) glow: vec4<f32>,
    @location(6) @interpolate(flat) shade: vec4<f32>,
    @location(7) @interpolate(flat) fall: vec4<f32>,
    @location(8) @interpolate(flat) hand: vec4<f32>,
    @location(9) @interpolate(flat) extra: vec4<f32>,
};

@vertex
fn vs(@builtin(vertex_index) v: u32, i: In) -> Out {
    let corner = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    )[v];
    // Room round the body for its shade, its glow and its wobble (the
    // piece's margin, as the processor reckons it).
    let margin = i.fall.w;
    let p = mix(i.rect.xy - vec2<f32>(margin), i.rect.xy + i.rect.zw + vec2<f32>(margin), corner);
    let ndc = (p - i.frame.xy) / max(i.frame.zw, vec2<f32>(1.0));
    var o: Out;
    o.pos = vec4<f32>(ndc.x * 2.0 - 1.0, 1.0 - ndc.y * 2.0, 0.0, 1.0);
    o.p = p;
    o.rect = i.rect;
    o.shape = i.shape;
    o.fill = i.fill;
    o.thread = i.thread;
    o.glow = i.glow;
    o.shade = i.shade;
    o.fall = i.fall;
    o.hand = i.hand;
    o.extra = i.extra;
    return o;
}

// The instance as the material takes it.
fn piece_of(o: Out) -> PieceIn {
    var pc: PieceIn;
    pc.half = o.rect.zw * 0.5;
    pc.c = o.rect.xy + pc.half;
    pc.r = o.shape.x;
    pc.kind = u32(o.shape.y);
    pc.seed = u32(o.shape.z);
    pc.height = o.shape.w;
    pc.hand = o.hand;
    pc.fuzz = o.extra.y;
    pc.fill = o.fill;
    pc.thread = o.thread;
    pc.glow = o.glow;
    pc.shade = o.shade;
    pc.blur = o.fall.x;
    pc.drop = o.fall.y;
    pc.scale = o.fall.z;
    pc.emit = o.extra.z;
    return pc;
}

@fragment
fn fs(o: Out) -> @location(0) vec4<f32> {
    let pc = piece_of(o);
    let sf = surface(pc, o.p);
    // The normal from the height's slope (in uniform control flow).
    let n = normalize(vec3<f32>(-dpdxFine(sf.h), -dpdyFine(sf.h), 1.0));
    return surface_colour(pc, sf, n, o.extra.x > 0.5);
}