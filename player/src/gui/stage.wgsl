// Karaoke mode's stage on the GPU (`stage/gpu.rs`): its shapes, each a
// signed distance, and its text from the atlas. Its kinds and the menus'
// plates' shapes (`round_box` among them) come before it; the liquid's
// maths, a string's nearest point, the shine's clock, the text's pop and
// the shared noise, the diploma's shapes,
// the felt and the clay, the effects and the music after it
// (`stage_gpu::shader`); the window's numbers (`Screen`) before it.
@group(0) @binding(0) var<uniform> screen: Screen;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var soft: sampler;
// The dough strings' middle lines, point by point (`snake.rs`).
@group(0) @binding(3) var<storage, read> paths: array<vec4<f32>>;
// The effects' looks (`fx::Spec::params`), and the music this frame.
@group(0) @binding(4) var<uniform> looks: array<vec4<f32>, FX_COUNT>;
@group(0) @binding(5) var<uniform> music: Music;
// The diploma's felt sheet, baked (`stage_gpu::bake`).
@group(0) @binding(6) var baked: texture_2d<f32>;
// How the theme dresses the effects (`theme::Theme::uniform`).
@group(0) @binding(7) var<uniform> theme: Theme;
// The felt's and the clay's swatches (the menus' own: red height, green
// tone) and their sampler, repeating: the stage's pieces of felt and clay
// (`made.wgsl`).
@group(0) @binding(8) var felt_tex: texture_2d<f32>;
@group(0) @binding(9) var clay_tex: texture_2d<f32>;
@group(0) @binding(10) var tiled: sampler;
// The words' dough, each word's strip as the kneading left it and each
// word's grid of the bits carried in its dough after the strips
// (`stage/gpu/knead.rs`), and the words' records (`shapes/dough.rs`).
@group(0) @binding(11) var<storage, read> dye: array<u32>;
@group(0) @binding(12) var<storage, read> doughs: array<DoughWord>;

fn path_point(i: u32) -> vec4<f32> {
    return paths[i];
}

struct In {
    @location(0) quad: vec4<f32>,
    @location(1) shape: vec4<f32>,
    @location(2) color: vec4<f32>,
    @location(3) color2: vec4<f32>,
    @location(4) params: vec4<f32>,
    @location(5) uv: vec4<f32>,
    @location(6) strain: vec4<f32>,
};

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) p: vec2<f32>,
    @location(1) @interpolate(flat) shape: vec4<f32>,
    @location(2) @interpolate(flat) color: vec4<f32>,
    @location(3) @interpolate(flat) color2: vec4<f32>,
    @location(4) @interpolate(flat) params: vec4<f32>,
    @location(5) @interpolate(flat) uv: vec4<f32>,
    @location(6) @interpolate(flat) quad: vec4<f32>,
    @location(7) @interpolate(flat) strain: vec4<f32>,
};

// How far this pipeline's shapes are shaken: the screen's shake, none for
// a pipeline that keeps still (`STILL`).
fn shaken() -> vec2<f32> {
    return select(screen.shake, vec2<f32>(0.0), STILL);
}

@vertex
fn vs(@builtin(vertex_index) v: u32, i: In) -> Out {
    var quad = i.quad;
    var o: Out;
    o.shape = i.shape;
    o.color = i.color;
    o.color2 = i.color2;
    o.params = i.params;
    // Text popping (round where, from when, how long).
    let k = u32(round(i.params.x));
    if k == K_TEXT && i.shape.w > 0.0 {
        let pop = i.shape;
        let s = label_pop(screen.time - pop.z, pop.w);
        quad = pop.xyxy + (quad - pop.xyxy) * s.x;
        o.color.a = o.color.a * s.y;
        o.color2.a = o.color2.a * s.y;
    }
    let corner = vec2<f32>(f32(v & 1u), f32((v >> 1u) & 1u));
    let p = mix(quad.xy, quad.zw, corner);
    // Text turned round its quad's middle (a slanted word): drawn there,
    // read where it was.
    var at = p;
    if k == K_TEXT && i.params.z != 0.0 {
        at = turn_about(p, (quad.xy + quad.zw) * 0.5, i.params.z);
    }
    // Shaken with the screen, but for the screen passes (the screen's own),
    // from the frame's corner (none but on the sheet's bake).
    let f = at + shaken() - screen.origin;
    o.pos = vec4<f32>(f.x / screen.size.x * 2.0 - 1.0, 1.0 - f.y / screen.size.y * 2.0, 0.0, 1.0);
    o.p = p;
    o.uv = i.uv;
    o.quad = quad;
    o.strain = i.strain;
    if GROUP == G_DOUGH_INK {
        // A label's glyph: the dough under it, once a glyph.
        o.strain = vec4<f32>(dough_glyph(u32(i.shape.x), i.shape.y, i.shape.z), 0.0, 0.0, 0.0);
    }
    return o;
}

// A colour as the frame takes it: linear where the frame is sRGB.
fn out_rgb(c: vec3<f32>) -> vec3<f32> {
    if screen.srgb > 0.5 {
        return pow(c, vec3<f32>(2.2));
    }
    return c;
}

// Over: `c` covering `a`; plus light `l` added.
fn over_plus(c: vec3<f32>, a: f32, l: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(out_rgb(c) * a + out_rgb(l), a);
}


// `p` turned by `a` (radians, clockwise on the screen) round `c`.
fn turn_about(p: vec2<f32>, c: vec2<f32>, a: f32) -> vec2<f32> {
    let s = sin(a);
    let co = cos(a);
    let d = p - c;
    return c + vec2<f32>(co * d.x - s * d.y, s * d.x + co * d.y);
}

fn segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
    return length(pa - ba * h);
}

// The glow of a shape `d` pixels outside it, over `size`.
fn glow(d: f32, size: f32) -> f32 {
    if size <= 0.0 {
        return 0.0;
    }
    let t = max(d, 0.0) / size;
    return exp(-t * t * 3.0) * (1.0 - smoothstep(0.85, 1.0, t));
}

// How a bubble strains at the time (bulging, wobbling as it nears full;
// overfilling, brighter, as it bursts): how much larger across and down,
// 1 while it shows (0 once it has torn: its drops and bits are drawn as
// particles), and its overfilling's flash.
fn bulged(o: Out) -> vec4<f32> {
    let s = strained(o.strain, screen.time);
    var flash = 0.0;
    if (u32(o.strain.w) & POPPING) != 0u {
        flash = clamp((screen.time - o.strain.y) / SWELL, 0.0, 1.0) * 0.3;
    }
    return vec4<f32>(s, flash);
}

// A liquid at `p`, `d` outside its shape, `u` along it (across, for a
// pill; along its middle line, for a string) within `span` (its front's
// waves in), `down` its depth there (0 its top, 1 its bottom), `flash`
// its bubble's overfilling: its top light to its bottom, a shine along its
// top and (a bubble's, `shimmering`) the light moving through it.
fn shade_liquid(o: Out, p: vec2<f32>, d: f32, u: f32, span: vec2<f32>, down: f32, flash: f32, shimmering: bool) -> vec4<f32> {
    let cover = clamp(0.5 - d, 0.0, 1.0);
    let along = smoothstep(span.x - 0.5, span.x + 0.5, u) * (1.0 - smoothstep(span.y - 0.5, span.y + 0.5, u));
    let col = mix(o.color.rgb, o.color2.rgb, down) + vec3<f32>(flash);
    var shine = (1.0 - smoothstep(0.0, 0.35, down)) * 0.35;
    if shimmering {
        shine = shine + 0.3 * shimmer(p.x, p.y, screen.time);
    }
    let gs = max(o.params.y, 1.0);
    let soft = smoothstep(span.x - gs, span.x, u) * (1.0 - smoothstep(span.y, span.y + gs, u));
    let a = cover * along * o.color.a;
    let g = glow(d, o.params.y) * soft * o.color2.a * 0.45;
    return over_plus(min(col + vec3<f32>(shine), vec3<f32>(1.0)), a, o.color2.rgb * g);
}

// A skin of glass `d` outside it, `down` its depth there, `flash` its
// overfilling: its body lighter at its top, outlined (`params.z` wide) and
// glowing (`params.y` far) in `color2`, the glow behind it (a dark body
// stays dark, a see-through one lit).
fn shade_skin(o: Out, d: f32, down: f32, flash: f32) -> vec4<f32> {
    let cover = clamp(0.5 - d, 0.0, 1.0);
    let outline = o.params.z;
    let edge = clamp(0.5 - abs(d + outline * 0.5) + outline * 0.5, 0.0, 1.0) * cover;
    let body = mix(o.color.rgb * (1.15 - 0.3 * down), vec3<f32>(1.0), flash);
    let a_body = cover * o.color.a;
    let col = mix(body, o.color2.rgb, edge * o.color2.a / max(a_body + edge * o.color2.a, 1e-4));
    let a = max(a_body, edge * o.color2.a);
    let g = glow(d, o.params.y) * o.color2.a * 0.5 * (1.0 - a);
    return over_plus(col, a, o.color2.rgb * g);
}

// A pill, or (`bubble`) a picture's bubble's liquid (straining with it),
// at `p`.
fn pill(o: Out, p: vec2<f32>, bubble: bool) -> vec4<f32> {
    var s = vec4<f32>(1.0, 1.0, 1.0, 0.0);
    if bubble {
        s = bulged(o);
        if s.z <= 0.0 {
            return vec4<f32>(0.0);
        }
    }
    let c = o.shape.xy;
    let half = o.shape.zw * s.xy;
    var r = o.params.w;
    if bubble {
        r = o.params.z;
    }
    if r <= 0.0 {
        r = min(half.x, half.y);
    }
    let d = round_box(p - c, half, r);
    let down = clamp((p.y - (c.y - half.y)) / max(2.0 * half.y, 1.0), 0.0, 1.0);
    if bubble {
        // Between its span (bulging with its bubble); its front (where it
        // is filling) a living surface.
        var span = vec2<f32>(c.x) + (o.uv.xy - vec2<f32>(c.x)) * s.x;
        if (u32(o.strain.w) & FRONT) != 0u {
            span.y = span.y + front((p.y - c.y) / max(half.y, 0.5), screen.time, amplitude(o.shape.w), o.uv.z);
        }
        return shade_liquid(o, p, d, p.x, span, down, s.w, bubble);
    }
    return shade_skin(o, d, down, s.w);
}

// How much of text at `x` is its rest (0: its filled side, 1: the rest),
// over a seam a pixel and a half wide at its `split` (the stage's
// `text_rest`). The split is kept within a little of the text's quad
// (`left`, `right`) first: text all filled has it at +infinity, all rest
// at -infinity, and an infinity in the seam's maths is NaN (Metal's fast
// maths may assume there are none).
fn text_rest(split: f32, left: f32, right: f32, x: f32) -> f32 {
    let s = clamp(split, left - 2.0, right + 2.0);
    return smoothstep(s - 0.75, s + 0.75, x);
}

// Text: its coverage from the atlas, filled (`color2`) left of the split
// and the rest (`color`) right of it (the other way round where it is
// filled from its right: `FROM_RIGHT`); the filled side in its pipeline's
// lyric treatment (`treat`; plain text as it is), the rest always plain
// (a shout is all filled: its split past its right end).
fn text(o: Out, p: vec2<f32>) -> vec4<f32> {
    let t = (p - o.quad.xy) / max(o.quad.zw - o.quad.xy, vec2<f32>(1.0));
    // Kept inside its own texels (their centres): never a column of the
    // text beside it in the atlas.
    let texel = clamp(mix(o.uv.xy, o.uv.zw, t), o.uv.xy + vec2<f32>(0.5), o.uv.zw - vec2<f32>(0.5));
    let uv = texel / screen.atlas;
    let a = textureSampleLevel(atlas, soft, uv, 0.0).r;
    // Filled from its right (a line running right to left): the rest left
    // of the split.
    let split = text_rest(o.params.y, o.quad.x, o.quad.z, p.x);
    let rest = select(split, 1.0 - split, (u32(o.strain.w) & FROM_RIGHT) != 0u);
    let filled = treat(o.color2.rgb, o.color2.a * a, o, p);
    let rest_a = o.color.a * a;
    let alpha = mix(filled.a, rest_a, rest);
    let premul = mix(filled.rgb * filled.a, o.color.rgb * rest_a, rest);
    return over_plus(premul / max(alpha, 1e-6), alpha, vec3<f32>(0.0));
}

// The diploma's sheet as it was baked (`stage_gpu::bake`), `shape.xy`
// where the bake's corner is now (a whole pixel): each pixel as it was
// drawn, the screen's shake taken back (the bake was not shaken).
fn baked_sheet(o: Out) -> vec4<f32> {
    let i = vec2<i32>(floor(o.pos.xy - shaken() - o.shape.xy));
    let hi = vec2<i32>(textureDimensions(baked)) - vec2<i32>(1);
    return textureLoad(baked, clamp(i, vec2<i32>(0), hi), 0);
}

// A shape of this pipeline's group (`GROUP`: `stage_gpu::Group`; the
// other groups' code is left out where it is compiled).
@fragment
fn fs(o: Out) -> @location(0) vec4<f32> {
    let k = u32(round(o.params.x));
    let p = o.p;
    if GROUP >= G_LYRIC {
        return text(o, p);
    }
    if GROUP >= G_SHAPES {
        return fx_shape(o, p, k);
    }
    if GROUP == G_BUBBLE {
        // A picture's bubble's liquid (its only kind).
        return pill(o, p, true);
    }
    if GROUP == G_DOUGH {
        // A word's string of dough (its only kind: the light's slopes
        // are taken in uniform control flow).
        return dough_string(o, p);
    }
    if GROUP == G_DOUGH_INK {
        return dough_ink(o, p);
    }
    if GROUP == G_COMET {
        // The singer's comet tail's light (its only kind).
        return comet_fan(o, p);
    }
    if GROUP == G_MADE {
        // A pill of felt or of matte clay: the badge, the score's and the
        // count-in's felt, Next's clay.
        return made_pill(o, p, k == K_FELT);
    }
    if GROUP == G_BITS {
        // A bit of felt or of matte clay, shaped and turned: the themes'
        // sprites.
        return made_bit(o, p, k == K_FELT_BIT);
    }

    if GROUP == G_RAYS {
        return rays_shape(o, p);
    }
    if GROUP == G_BAKED {
        return baked_sheet(o);
    }
    if k == K_PILL {
        return pill(o, p, false);
    }
    if k == K_SEGMENT {
        let d = segment(p, o.shape.xy, o.shape.zw) - o.params.y;
        let cover = clamp(0.5 - d, 0.0, 1.0);
        let g = glow(d, o.params.z) * o.color2.a;
        return over_plus(o.color.rgb, cover * o.color.a, o.color2.rgb * g);
    }
    if k == K_SPARK {
        // A spark: a core and two crossed rays, turned, all light.
        let s = sin(o.shape.w);
        let co = cos(o.shape.w);
        let q0 = p - o.shape.xy;
        let q = abs(vec2<f32>(co * q0.x - s * q0.y, s * q0.x + co * q0.y));
        let size = max(o.shape.z, 0.5);
        let core = exp(-dot(q, q) / (size * size * 0.05));
        let thin = max(size * 0.07, 0.8);
        let ray_x = exp(-q.y * q.y / (thin * thin)) * pow(clamp(1.0 - q.x / size, 0.0, 1.0), 1.6);
        let ray_y = exp(-q.x * q.x / (thin * thin)) * pow(clamp(1.0 - q.y / size, 0.0, 1.0), 1.6);
        let halo = exp(-dot(q, q) / (size * size * 0.18)) * 0.35;
        let light = (core + max(ray_x, ray_y) * 0.9 + halo) * o.color.a;
        return vec4<f32>(out_rgb(o.color.rgb) * light, 0.0);
    }
    if k == K_DISC {
        let d = length(p - o.shape.xy) - o.shape.z;
        let cover = clamp(0.5 - d, 0.0, 1.0);
        let g = glow(d, o.shape.w) * o.color2.a;
        return over_plus(o.color.rgb, cover * o.color.a, o.color2.rgb * g);
    }
    return text(o, p);
}
