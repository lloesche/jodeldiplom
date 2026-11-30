// The menus' felt and clay, one instanced draw a widget's plates: each
// instance a rounded piece of felt or clay (or the window's felt ground),
// its shape and light worked out here (`shape.wgsl`), its wool fibres or
// clay prints read from a small swatch (red: height, green: tone).
// Everything is in the window's pixels; the colours come per instance
// from the theme's dress, linear.

@group(0) @binding(0) var felt_tex: texture_2d<f32>;
@group(0) @binding(1) var clay_tex: texture_2d<f32>;
@group(0) @binding(2) var tiled: sampler;

const FELT: u32 = 0u;
const CLAY: u32 = 1u;
const GROUND: u32 = 2u;

// A swatch's texels a point: one tile is about 170 points across.
const TEXELS: f32 = 6.0;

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

// The felt's fibres at `q` (points, fixed to the piece): (height 0..1,
// tone -1..1, how much fibre stands there 0..1).
fn felt_detail(q: vec2<f32>, seed: u32) -> vec3<f32> {
    let off = vec2<f32>(f32(seed % 13u) * 37.0, f32(seed % 7u) * 53.0);
    let uv = (q * TEXELS + off) / vec2<f32>(textureDimensions(felt_tex));
    let t = textureSampleLevel(felt_tex, tiled, uv, 0.0);
    return vec3<f32>(t.r, (t.g - 0.5) * 2.0, smoothstep(0.45, 0.8, t.r));
}

// The clay's prints and tool marks at `q`: (height 0..1, tone -1..1).
fn clay_detail(q: vec2<f32>, seed: u32) -> vec2<f32> {
    let off = vec2<f32>(f32(seed % 11u) * 41.0, f32(seed % 5u) * 67.0);
    let uv = (q * TEXELS + off) / vec2<f32>(textureDimensions(clay_tex));
    let t = textureSampleLevel(clay_tex, tiled, uv, 0.0);
    return vec2<f32>(t.r, (t.g - 0.5) * 2.0);
}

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

// The soft shade a piece casts and the tight one at its foot,
// premultiplied.
fn cast_shade(o: Out, c: vec2<f32>, half: vec2<f32>, r: f32) -> vec4<f32> {
    let scale = o.fall.z;
    let blur = max(o.fall.x, 0.5);
    let off = vec2<f32>(0.0, o.fall.y);
    let soft = 1.0 - smoothstep(-blur, blur, round_box(o.p - c - off, half, r));
    let lift = max(o.shape.w, 0.0);
    let d2 = round_box(o.p - c - off * 0.25, half, r);
    let tight = (1.0 - smoothstep(-0.5 * scale, 2.0 * scale, d2)) * clamp(lift / (2.0 * scale), 0.0, 1.0);
    let a = clamp(soft * o.shade.a + tight * 0.35 * min(o.shade.a * 2.0, 1.0), 0.0, 0.9) * o.fill.a;
    return vec4<f32>(o.shade.rgb * a, a);
}

// A piece of felt (`felt`) or clay.
fn piece(o: Out, felt: bool) -> Surf {
    var s: Surf;
    let scale = o.fall.z;
    let c = o.rect.xy + o.rect.zw * 0.5;
    let half = o.rect.zw * 0.5;
    let r = min(o.shape.x, min(half.x, half.y));
    let seed = u32(o.shape.z);
    let q = (o.p - o.rect.xy) / scale;
    var wob = 0.0;
    if o.hand.x > 0.0 {
        wob = wobble((o.p - c) / max(half, vec2<f32>(1.0)), seed, o.hand.x);
    }
    let d = round_box(o.p - c, half, r) + wob;
    let height = o.shape.w;
    var col = o.fill.rgb;
    var detail_h = 0.0;
    var cover = 0.0;
    var stray = 0.0;
    s.spec = 0.0;
    s.shin = 8.0;
    s.sheen = 0.0;
    var bevel = 5.0 * scale;
    if felt {
        let f = felt_detail(q, seed);
        // Fuzzy edge: fibres push the edge in and out, a few stray ones
        // lie just outside.
        let fuzz = o.extra.y;
        let dd = d - (f.x - 0.45) * 1.6 * scale * fuzz;
        cover = clamp(0.5 - dd, 0.0, 1.0);
        stray = f.z * (1.0 - smoothstep(0.0, 2.2 * scale * fuzz, d)) * step(0.0, dd) * 0.85 * fuzz;
        detail_h = f.x * 0.55 * scale;
        col = col * (0.9 + 0.2 * f.y);
        s.sheen = 0.25 + 0.4 * f.z;
    } else {
        // Matte clay: a faint sheen, its prints calm, its colour mottled a
        // little where it was kneaded.
        cover = clamp(0.5 - d, 0.0, 1.0);
        let cl = clay_detail(q, seed);
        detail_h = (cl.x - 0.5) * 0.45 * 0.55 * scale;
        col = col * (1.0 + 0.12 * cl.y) * (1.0 + 0.09 * (plate_noise(q / 16.0, seed + 21u) - 0.5));
        s.spec = 0.035;
        s.shin = 5.0;
        bevel = min(min(half.x, half.y) * 0.95, 14.0 * scale);
    }
    if height < 0.0 {
        bevel = min(min(half.x, half.y), 4.0 * scale);
    }
    var h = height * profile(-d, bevel, o.hand.y) + detail_h;
    if o.hand.z > 0.0 {
        h = h - o.hand.z * dent(o.p - c, half, h4(vec2<i32>(i32(seed), 11), 2u), scale);
    }
    if o.thread.a > 0.0 {
        let inset = o.hand.w;
        let hh = max(half - vec2<f32>(inset), vec2<f32>(1.0));
        let st = stitch(o.p - c, hh, max(r - inset, 1.0), wob, scale);
        col = col * (1.0 - 0.45 * st.z * o.thread.a);
        col = mix(col, o.thread.rgb * st.w, st.x * o.thread.a);
        h = h + sqrt(st.y) * 0.9 * scale * st.x;
    }
    s.albedo = col;
    s.alpha = max(cover, stray) * o.fill.a;
    s.h = h;
    s.under = vec4<f32>(0.0);
    if height >= 0.0 && o.shade.a > 0.0 {
        s.under = cast_shade(o, c, half, r);
    }
    s.add = vec3<f32>(0.0);
    if o.glow.a > 0.0 {
        let gl = 1.0 - smoothstep(0.0, 10.0 * scale, max(d, 0.0));
        s.add = o.glow.rgb * gl * o.glow.a * (1.0 - cover) * 0.6;
    }
    return s;
}

// The window's felt ground.
fn ground(o: Out) -> Surf {
    var s: Surf;
    let scale = o.fall.z;
    let q = (o.p - o.rect.xy) / scale;
    let f = felt_detail(q * 0.8, u32(o.shape.z));
    s.albedo = o.fill.rgb * (0.88 + 0.18 * f.y);
    s.alpha = o.fill.a;
    s.h = f.x * 0.5 * scale;
    s.spec = 0.0;
    s.shin = 8.0;
    s.sheen = 0.3;
    s.under = vec4<f32>(0.0);
    s.add = vec3<f32>(0.0);
    return s;
}

// Linear light as sRGB.
fn encode(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(1e-6)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs(o: Out) -> @location(0) vec4<f32> {
    let kind = u32(o.shape.y);
    var sf: Surf;
    if kind == GROUND {
        sf = ground(o);
    } else {
        sf = piece(o, kind == FELT);
    }
    // The normal from the height's slope (in uniform control flow).
    let n = normalize(vec3<f32>(-dpdxFine(sf.h), -dpdyFine(sf.h), 1.0));
    let lit = light(n, sf.spec, sf.shin);
    // A warm light: the felt's fibres and the clay's prints catch it.
    let warm = vec3<f32>(1.0, 0.95, 0.86);
    let rim = sf.sheen * (1.0 - n.z) * 0.6;
    var col = sf.albedo * lit.x * warm + vec3<f32>(lit.y) * warm + sf.albedo * rim;
    // A lit bead's colour shining through it, brightest on its dome.
    col = lamp(col, sf.albedo, o.extra.z, sf.h / max(o.shape.w, 1e-3));
    let a = sf.alpha;
    let res = vec4<f32>(col * a, a) + sf.under * (1.0 - a);
    // The glow is light added over whatever is there.
    var rgb = res.rgb + sf.add;
    if o.extra.x < 0.5 {
        rgb = encode(res.rgb / max(res.a, 1e-4)) * res.a + encode(sf.add);
    }
    return vec4<f32>(rgb, res.a);
}
