// The stage's pieces of felt and matte clay (`stage/shapes/made.rs`): a
// pill of either, shaped and lit as the menus' plates are (`plates.wgsl`,
// over the same shapes, `plate/shape.wgsl`), its fibres or prints from the
// same swatches. The stage draws its kinds in runs, outside uniform control
// flow, so a piece takes its normal from its height a pixel across and a
// pixel down, not from derivatives.

// A swatch's texels a point: one tile is about 170 points across.
const MADE_TEXELS: f32 = 6.0;

// A piece's shape at `rel` from its middle, its half size `half`, its
// corners `r`, `scale` pixels a point: how far `rel` lies outside its
// outline (wobbling by `hand.x` where it is hand-made) and how high it is
// there (`height` at the top: felt's soft bevel, clay's rolled edge
// `hand.y` wide and a thumb's dent `hand.z` deep), the swatch aside.
fn made_body(rel: vec2<f32>, half: vec2<f32>, r: f32, seed: u32, hand: vec4<f32>, height: f32, felt: bool, scale: f32) -> vec2<f32> {
    var wob = 0.0;
    if hand.x > 0.0 {
        wob = wobble(rel / max(half, vec2<f32>(1.0)), seed, hand.x);
    }
    let d = round_box(rel, half, r) + wob;
    var bevel = 5.0 * scale;
    var roll = 0.0;
    if !felt {
        bevel = min(min(half.x, half.y) * 0.95, 14.0 * scale);
        roll = hand.y;
    }
    var h = height * profile(-d, bevel, roll);
    if hand.z > 0.0 {
        h = h - hand.z * dent(rel, half, h4(vec2<i32>(i32(seed), 11), 2u), scale);
    }
    return vec2<f32>(d, h);
}

// The swatch's height and tone (-1 to 1) at `q` points from a piece's
// corner: the felt's fibres, or the clay's prints.
fn made_detail(q: vec2<f32>, seed: u32, felt: bool) -> vec2<f32> {
    var t = vec4<f32>(0.5);
    if felt {
        let off = vec2<f32>(f32(seed % 13u) * 37.0, f32(seed % 7u) * 53.0);
        let uv = (q * MADE_TEXELS + off) / vec2<f32>(textureDimensions(felt_tex));
        t = textureSampleLevel(felt_tex, tiled, uv, 0.0);
    } else {
        let off = vec2<f32>(f32(seed % 11u) * 41.0, f32(seed % 5u) * 67.0);
        let uv = (q * MADE_TEXELS + off) / vec2<f32>(textureDimensions(clay_tex));
        t = textureSampleLevel(clay_tex, tiled, uv, 0.0);
    }
    return vec2<f32>(t.r, (t.g - 0.5) * 2.0);
}

// How high the swatch lifts the surface (pixels) for its `detail`: felt's
// fibres stand up, clay's prints are shallow.
fn made_lift(detail: vec2<f32>, felt: bool, scale: f32) -> f32 {
    if felt {
        return detail.x * 0.55 * scale;
    }
    return (detail.x - 0.5) * 0.45 * 0.55 * scale;
}

// A pill of felt (`felt`) or matte clay at `p` (`stage/shapes/made.rs`
// says what its numbers are): its body lit from the upper left, felt's
// fuzzy edge and its stitches in `color2`, clay's glow in `color2`, the
// soft shade it casts under it.
fn made_pill(o: Out, p: vec2<f32>, felt: bool) -> vec4<f32> {
    let c = o.shape.xy;
    let half = o.shape.zw;
    let r = min(o.params.y, min(half.x, half.y));
    let height = o.params.z;
    let seed = u32(o.params.w);
    let hand = o.uv;
    let scale = max(o.strain.x, 0.5);
    let fuzz = o.strain.y;
    let rel = p - c;
    let corner = c - half;
    let b0 = made_body(rel, half, r, seed, hand, height, felt, scale);
    let bx = made_body(rel + vec2<f32>(1.0, 0.0), half, r, seed, hand, height, felt, scale);
    let by = made_body(rel + vec2<f32>(0.0, 1.0), half, r, seed, hand, height, felt, scale);
    let d0 = made_detail((p - corner) / scale, seed, felt);
    let dx = made_detail((p + vec2<f32>(1.0, 0.0) - corner) / scale, seed, felt);
    let dy = made_detail((p + vec2<f32>(0.0, 1.0) - corner) / scale, seed, felt);
    let h0 = b0.y + made_lift(d0, felt, scale);
    let hx = bx.y + made_lift(dx, felt, scale);
    let hy = by.y + made_lift(dy, felt, scale);
    let n = normalize(vec3<f32>(h0 - hx, h0 - hy, 1.0));
    var col = o.color.rgb;
    var cover = 0.0;
    var stray = 0.0;
    var spec = 0.0;
    var shin = 8.0;
    var sheen = 0.0;
    if felt {
        let dd = b0.x - (d0.x - 0.45) * 1.6 * scale * fuzz;
        cover = clamp(0.5 - dd, 0.0, 1.0);
        let fibre = smoothstep(0.45, 0.8, d0.x);
        stray = fibre * (1.0 - smoothstep(0.0, 2.2 * scale * fuzz + 0.01, b0.x)) * step(0.0, dd) * 0.85 * fuzz;
        col = col * (0.9 + 0.2 * d0.y);
        sheen = 0.25 + 0.4 * fibre;
        if o.color2.a > 0.0 {
            let inset = hand.w;
            var wob = 0.0;
            if hand.x > 0.0 {
                wob = wobble(rel / max(half, vec2<f32>(1.0)), seed, hand.x);
            }
            let hh = max(half - vec2<f32>(inset), vec2<f32>(1.0));
            let st = stitch(rel, hh, max(r - inset, 1.0), wob, scale);
            col = col * (1.0 - 0.45 * st.z * o.color2.a);
            col = mix(col, o.color2.rgb * st.w, st.x * o.color2.a);
        }
    } else {
        cover = clamp(0.5 - b0.x, 0.0, 1.0);
        col = col * (1.0 + 0.12 * d0.y);
        spec = 0.035;
        shin = 5.0;
    }
    let lit = light(n, spec, shin);
    let warm = vec3<f32>(1.0, 0.95, 0.86);
    let rim = sheen * (1.0 - n.z) * 0.6;
    let shaded = min(col * lit.x * warm + vec3<f32>(lit.y) * warm + col * rim, vec3<f32>(1.0));
    let a = max(cover, stray) * o.color.a;
    // The soft shade it casts, under it, where it stands up.
    var under = 0.0;
    if height > 0.0 && o.strain.z > 0.0 {
        let blur = max(5.0 * scale, 0.5);
        let drop = vec2<f32>(0.0, o.strain.w);
        let soft = 1.0 - smoothstep(-blur, blur, round_box(rel - drop, half, r));
        under = clamp(soft * o.strain.z, 0.0, 0.9) * (1.0 - a) * o.color.a;
    }
    // Clay's glow, light added round it.
    var shine_add = vec3<f32>(0.0);
    if !felt && o.color2.a > 0.0 {
        let g = 1.0 - smoothstep(0.0, 10.0 * scale, max(b0.x, 0.0));
        shine_add = o.color2.rgb * (g * o.color2.a * (1.0 - cover) * 0.6);
    }
    return vec4<f32>(out_rgb(shaded) * a + out_rgb(shine_add), a + under);
}