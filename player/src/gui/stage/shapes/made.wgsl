// The stage's pieces of felt and matte clay (`stage/shapes/made.rs`): the
// menus' material itself (`plate/surface.wgsl`, over `plate/shape.wgsl`),
// this pipeline only unpacking its instance into a `PieceIn` and taking
// the normal from the surface's height a pixel across and a pixel down
// (the stage draws its kinds in runs, outside uniform control flow: no
// derivatives). `made.rs`'s `instance` says how a piece is packed.

// A felt (`felt`) or clay piece's instance as the material takes it.
fn made_piece(o: Out, felt: bool) -> PieceIn {
    var pc: PieceIn;
    pc.c = o.shape.xy;
    pc.half = o.shape.zw;
    pc.r = o.params.y;
    pc.height = o.params.z;
    pc.seed = u32(o.params.w);
    pc.fill = o.color;
    pc.shade = vec4<f32>(0.0, 0.0, 0.0, o.uv.w);
    pc.scale = max(o.strain.x, 0.5);
    pc.blur = o.strain.z;
    pc.drop = o.strain.w;
    if felt {
        pc.kind = PLATE_FELT;
        pc.hand = vec4<f32>(o.uv.x, 0.0, 0.0, o.uv.y);
        pc.fuzz = o.strain.y;
        pc.emit = 0.0;
        pc.thread = o.color2;
        pc.glow = vec4<f32>(0.0);
    } else {
        pc.kind = PLATE_CLAY;
        pc.hand = vec4<f32>(o.uv.x, o.uv.y, o.uv.z, 0.0);
        pc.fuzz = 0.0;
        pc.emit = o.strain.y;
        pc.thread = vec4<f32>(0.0);
        pc.glow = o.color2;
    }
    return pc;
}

// A pill of felt (`felt`) or matte clay at `p`.
fn made_pill(o: Out, p: vec2<f32>, felt: bool) -> vec4<f32> {
    let pc = made_piece(o, felt);
    let s0 = surface(pc, p);
    let sx = surface(pc, p + vec2<f32>(1.0, 0.0));
    let sy = surface(pc, p + vec2<f32>(0.0, 1.0));
    let n = normalize(vec3<f32>(s0.h - sx.h, s0.h - sy.h, 1.0));
    return surface_colour(pc, s0, n, screen.srgb > 0.5);
}