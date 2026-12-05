// The felt and the matte clay as one material, the menus' plates
// (`plates.wgsl`) and the karaoke stage's pieces (`stage/shapes/made.wgsl`)
// alike: a piece's surface at a point ([`surface`]: its shape from
// `shape.wgsl`, its wool fibres or clay prints from the two swatches, its
// stitches, the shade it casts, the glow round it), and its colour once its
// normal is known ([`surface_colour`]). Each pipeline only unpacks its own
// instance into a `PieceIn` and works out the normal its way. The swatches
// and their sampler are the pipeline's: `felt_tex`, `clay_tex`, `tiled`.

const PLATE_FELT: u32 = 0u;
const PLATE_CLAY: u32 = 1u;
const PLATE_GROUND: u32 = 2u;

// A swatch's texels a point: one tile is about 170 points across.
const PLATE_TEXELS: f32 = 6.0;

// A piece as the material takes it, in the frame's pixels: its middle, its
// half size, its corners; what it is (`PLATE_` kinds), what fixes its hand
// and where its swatch is read, how high it stands (under 0: sunk); its
// hand (wobble, rolled edge, thumb's dent, stitches' inset); how fuzzy
// felt's edge is; its colour, its stitches' thread, its glow, its shade
// (each linear light with how much of it shows), the shade's blur and drop;
// pixels a point; the light it gives off.
struct PieceIn {
    c: vec2<f32>,
    half: vec2<f32>,
    r: f32,
    kind: u32,
    seed: u32,
    height: f32,
    hand: vec4<f32>,
    fuzz: f32,
    fill: vec4<f32>,
    thread: vec4<f32>,
    glow: vec4<f32>,
    shade: vec4<f32>,
    blur: f32,
    drop: f32,
    scale: f32,
    emit: f32,
};

// A surface as lit: its colour, how much of it covers, its height in
// pixels (for its normal), its light, what lies under it (its shade,
// premultiplied) and light added round it (a glow).
struct Surf {
    albedo: vec3<f32>,
    alpha: f32,
    h: f32,
    spec: f32,
    shin: f32,
    sheen: f32,
    under: vec4<f32>,
    add: vec3<f32>,
};

// The felt's fibres at `q` (points, fixed to the piece): (height 0..1,
// tone -1..1, how much fibre stands there 0..1).
fn felt_detail(q: vec2<f32>, seed: u32) -> vec3<f32> {
    let off = vec2<f32>(f32(seed % 13u) * 37.0, f32(seed % 7u) * 53.0);
    let uv = (q * PLATE_TEXELS + off) / vec2<f32>(textureDimensions(felt_tex));
    let t = textureSampleLevel(felt_tex, tiled, uv, 0.0);
    return vec3<f32>(t.r, (t.g - 0.5) * 2.0, smoothstep(0.45, 0.8, t.r));
}

// The clay's prints and tool marks at `q`: (height 0..1, tone -1..1).
fn clay_detail(q: vec2<f32>, seed: u32) -> vec2<f32> {
    let off = vec2<f32>(f32(seed % 11u) * 41.0, f32(seed % 5u) * 67.0);
    let uv = (q * PLATE_TEXELS + off) / vec2<f32>(textureDimensions(clay_tex));
    let t = textureSampleLevel(clay_tex, tiled, uv, 0.0);
    return vec2<f32>(t.r, (t.g - 0.5) * 2.0);
}

// Matte clay's light: a faint sheen.
const CLAY_SPEC: f32 = 0.035;
const CLAY_SHIN: f32 = 5.0;

// Matte clay of colour `col` and height `h` at `q` (points, fixed to the
// piece), `scale` pixels a point: its prints in its height, its colour
// mottled a little where it was kneaded. Every piece of clay's, a plate's
// and a word's string of dough (`dough.wgsl`).
struct Clayed {
    albedo: vec3<f32>,
    h: f32,
};

fn clay_surface(q: vec2<f32>, seed: u32, col: vec3<f32>, h: f32, scale: f32) -> Clayed {
    let cl = clay_detail(q, seed);
    var c: Clayed;
    c.h = h + (cl.x - 0.5) * 0.45 * 0.55 * scale;
    c.albedo = col * (1.0 + 0.12 * cl.y) * (1.0 + 0.09 * (plate_noise(q / 16.0, seed + 21u) - 0.5));
    return c;
}

// Piece `pc`'s surface at `p` (the frame's pixels).
fn surface(pc: PieceIn, p: vec2<f32>) -> Surf {
    var s: Surf;
    let scale = pc.scale;
    let q = (p - (pc.c - pc.half)) / scale;
    s.under = vec4<f32>(0.0);
    s.add = vec3<f32>(0.0);
    s.spec = 0.0;
    s.shin = 8.0;
    if pc.kind == PLATE_GROUND {
        let f = felt_detail(q * 0.8, pc.seed);
        s.albedo = pc.fill.rgb * (0.88 + 0.18 * f.y);
        s.alpha = pc.fill.a;
        s.h = f.x * 0.5 * scale;
        s.sheen = 0.3;
        return s;
    }
    let rel = p - pc.c;
    let r = min(pc.r, min(pc.half.x, pc.half.y));
    let b = plate_body(rel, pc.half, r, pc.seed, pc.hand, pc.height, pc.kind == PLATE_FELT, scale);
    var st = vec4<f32>(0.0);
    if pc.thread.a > 0.0 {
        let line = stitch_line(pc.half, r, pc.hand.w);
        st = stitch(rel, line.xy, line.z, b.z, scale);
    }
    var shaded = 0.0;
    if pc.height >= 0.0 && pc.shade.a > 0.0 {
        shaded = plate_cast(rel, pc.half, r, pc.blur, pc.drop, pc.height, pc.shade.a, scale);
    }
    return surface_made(pc, q, b, st, shaded);
}

// Piece `pc`'s felt or clay at `q` (points, fixed to the piece), its body
// `b` there (how far outside its outline, how high, its wobble), its
// stitch `st` there (as `stitch` gives it; none where it has no thread)
// and how dark the shade it casts is there (`plate_cast`'s): whatever its
// outline, a plate's rounded box ([`surface`]) or a stage bit's shape
// (`stage/shapes/bits.wgsl`).
fn surface_made(pc: PieceIn, q: vec2<f32>, b: vec3<f32>, st: vec4<f32>, shaded: f32) -> Surf {
    var s: Surf;
    let scale = pc.scale;
    s.under = vec4<f32>(0.0);
    s.add = vec3<f32>(0.0);
    s.spec = 0.0;
    s.shin = 8.0;
    let felt = pc.kind == PLATE_FELT;
    var col = pc.fill.rgb;
    var cover = 0.0;
    var stray = 0.0;
    var h = b.y;
    s.sheen = 0.0;
    if felt {
        let f = felt_detail(q, pc.seed);
        let fz = plate_fuzzy(b.x, f.x, f.z, pc.fuzz, scale);
        cover = fz.x;
        stray = fz.y;
        h = h + f.x * 0.55 * scale;
        col = col * (0.9 + 0.2 * f.y);
        s.sheen = 0.25 + 0.4 * f.z;
    } else {
        // Matte clay: a faint sheen, its prints calm, its colour mottled a
        // little where it was kneaded.
        cover = clamp(0.5 - b.x, 0.0, 1.0);
        let c = clay_surface(q, pc.seed, col, h, scale);
        h = c.h;
        col = c.albedo;
        s.spec = CLAY_SPEC;
        s.shin = CLAY_SHIN;
    }
    if pc.thread.a > 0.0 {
        col = col * (1.0 - 0.45 * st.z * pc.thread.a);
        col = mix(col, pc.thread.rgb * st.w, st.x * pc.thread.a);
        h = h + sqrt(st.y) * 0.9 * scale * st.x;
    }
    s.albedo = col;
    // A stitch covers as much as its thread, never less than its felt (`st`
    // is none without a thread). A thread is never more opaque than its
    // felt (pieces fade both alike), except where a piece asks for it: a
    // see-through felt whose stitches stay whole.
    s.alpha = max(cover, stray) * max(pc.fill.a, st.x * pc.thread.a);
    s.h = h;
    if shaded > 0.0 {
        let a = shaded * pc.fill.a;
        s.under = vec4<f32>(pc.shade.rgb * a, a);
    }
    if pc.glow.a > 0.0 {
        s.add = pc.glow.rgb * (plate_glowing(b.x, cover, scale) * pc.glow.a);
    }
    return s;
}

// Piece `pc`'s surface `sf` facing `n`, premultiplied: lit, a lit bead's
// colour shining through it, over its shade, its glow added; in linear
// light where the frame takes it (`linear_out`), else encoded.
fn surface_colour(pc: PieceIn, sf: Surf, n: vec3<f32>, linear_out: bool) -> vec4<f32> {
    var col = plate_shine(sf.albedo, n, sf.spec, sf.shin, sf.sheen);
    col = lamp(col, sf.albedo, pc.emit, sf.h / max(pc.height, 1e-3));
    return surface_out(col, sf.alpha, sf.under, sf.add, linear_out);
}

// A surface lit as `col` covering `a`, over what lies under it (`under`,
// premultiplied), light `add` added: premultiplied, in linear light where
// the frame takes it (`linear_out`), else encoded. Every piece's.
fn surface_out(col: vec3<f32>, a: f32, under: vec4<f32>, add: vec3<f32>, linear_out: bool) -> vec4<f32> {
    let res = vec4<f32>(col * a, a) + under * (1.0 - a);
    if linear_out {
        return vec4<f32>(res.rgb + add, res.a);
    }
    return vec4<f32>(plate_encode(res.rgb / max(res.a, 1e-4)) * res.a + plate_encode(add), res.a);
}