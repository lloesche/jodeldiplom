// The plates' shapes as maths, with nothing bound: a rounded box's
// distance, its outline's arc length, a hand-shaped wobble round it, the
// body's profile (a bevel, or clay's thick rolled edge), a thumb's dent, a
// running stitch along its edge, the light on a slope and the light a lit
// bead gives off; a piece's body, felt's fuzzy edge, the shade cast, the
// glow, the warm light's colour and the encoding into sRGB: everything of
// the material but the swatches' reads (`surface.wgsl`). Held to their
// processor's twins (`plate::shape`) by the shader checks.

// How far `p` (from the middle) is outside a box of half size `half`
// with corners `r` (negative inside).
fn round_box(p: vec2<f32>, half: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - half + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn hash_u(x: u32) -> u32 {
    let v = x * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}

// Four numbers in 0..1 for cell `c` and key `k`.
fn h4(c: vec2<i32>, k: u32) -> vec4<f32> {
    let a = hash_u((bitcast<u32>(c.x) * 73856093u) ^ (bitcast<u32>(c.y) * 19349663u) ^ (k * 83492791u));
    let b = hash_u(a);
    let d = hash_u(b);
    let e = hash_u(d);
    return vec4<f32>(f32(a >> 8u), f32(b >> 8u), f32(d >> 8u), f32(e >> 8u)) / 16777216.0;
}

// Smooth value noise at `p` for key `k`, 0..1.
fn plate_noise(p: vec2<f32>, k: u32) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = h4(i, k).x;
    let b = h4(i + vec2<i32>(1, 0), k).x;
    let c = h4(i + vec2<i32>(0, 1), k).x;
    let d = h4(i + vec2<i32>(1, 1), k).x;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// The angle of `(x, y)` from the x axis, as atan2 has it, and 0 for the
// zero vector (where atan2 is undefined: NaN on some GPUs).
fn angle(y: f32, x: f32) -> f32 {
    let zero = abs(y) + abs(x) < 1e-12;
    return atan2(y, select(x, 1.0, zero));
}

// Where along the outline of a rounded box (half size `hh`, corners `r`)
// the point `q` (from its middle) lies, as arc length from the top-left
// of its top edge, clockwise; and the outline's whole length.
fn perimeter(q: vec2<f32>, hh: vec2<f32>, r: f32) -> vec2<f32> {
    let a = max(hh - vec2<f32>(r), vec2<f32>(0.0));
    let lt = 2.0 * a.x;
    let ls = 2.0 * a.y;
    let arc = 1.5707963 * r;
    let total = 2.0 * lt + 2.0 * ls + 4.0 * arc;
    var s = 0.0;
    if q.x > a.x && q.y < -a.y {
        let v = q - vec2<f32>(a.x, -a.y);
        s = lt + angle(v.x, -v.y) * r;
    } else if q.x > a.x && q.y > a.y {
        let v = q - a;
        s = lt + arc + ls + angle(v.y, v.x) * r;
    } else if q.x < -a.x && q.y > a.y {
        let v = q - vec2<f32>(-a.x, a.y);
        s = 2.0 * lt + 2.0 * arc + ls + angle(-v.x, v.y) * r;
    } else if q.x < -a.x && q.y < -a.y {
        let v = q + a;
        s = 2.0 * lt + 3.0 * arc + 2.0 * ls + angle(-v.y, -v.x) * r;
    } else {
        // An edge: the nearest of the four.
        let dx = hh.x - abs(q.x);
        let dy = hh.y - abs(q.y);
        if dy <= dx {
            if q.y < 0.0 {
                s = q.x + a.x;
            } else {
                s = 2.0 * arc + lt + ls + (a.x - q.x);
            }
        } else {
            if q.x > 0.0 {
                s = lt + arc + (q.y + a.y);
            } else {
                s = 2.0 * lt + 3.0 * arc + ls + (a.y - q.y);
            }
        }
    }
    return vec2<f32>(s, total);
}

// Half a stitch's thread's width, in points, and how far its soft edge
// reaches past it, in pixels; the weights of a hand-shaped outline's
// harmonics (`wobble`). Twins of `plate.rs`'s, which the processor's
// `shape.rs` takes.
const THREAD_HALF: f32 = 0.85;
const THREAD_SOFT: f32 = 0.5;
const HARMONICS: vec3<f32> = vec3<f32>(0.5, 0.35, 0.2);

// How far a hand-shaped outline lies out of the box at `rel` (the point
// from the middle over the half size): a low wobble of the 2nd, 3rd and
// 5th harmonics, fixed by `seed`, `amount` at most (about).
fn wobble(rel: vec2<f32>, seed: u32, amount: f32) -> f32 {
    let th = angle(rel.y, rel.x);
    let ph = h4(vec2<i32>(i32(seed), 3), 1u) * 6.2831853;
    return (sin(2.0 * th + ph.x) * HARMONICS.x + sin(3.0 * th + ph.y) * HARMONICS.y + sin(5.0 * th + ph.z) * HARMONICS.z) * amount;
}

// The body's height (0 to 1) `inside` its edge: a rounded bevel `bevel`
// wide, or (`roll` over 0) a thick rolled edge `roll` wide whose middle
// lies a little lower.
fn profile(inside: f32, bevel: f32, roll: f32) -> f32 {
    if roll > 0.0 {
        let tr = inside / roll;
        let tc = clamp(tr, 0.0, 1.0);
        return sqrt(1.0 - (1.0 - tc) * (1.0 - tc)) * (1.0 - 0.3 * smoothstep(1.0, 2.6, tr));
    }
    let t = clamp(inside / max(bevel, 1e-3), 0.0, 1.0);
    return sqrt(1.0 - (1.0 - t) * (1.0 - t));
}

// A thumb's dent, as a share of its depth, at `rel` (from the body's
// middle) on a body of half size `half`, `scale` pixels a point: a
// shallow bowl towards one end (`r4`, fixed per body, picks which),
// clear of the label in the middle.
fn dent(rel: vec2<f32>, half: vec2<f32>, r4: vec4<f32>, scale: f32) -> f32 {
    let side = select(-1.0, 1.0, r4.x > 0.5);
    let at = vec2<f32>(side * max(half.x - half.y * 0.9, half.x * 0.45), (r4.y - 0.5) * half.y * 0.4);
    let ang = r4.z * 3.14159;
    let v = rel - at;
    let rot = vec2<f32>(v.x * cos(ang) + v.y * sin(ang), -v.x * sin(ang) + v.y * cos(ang));
    let e = length(rot / (vec2<f32>(7.0, 5.0) * scale));
    let bowl = max(1.0 - e * e, 0.0);
    return bowl * bowl;
}

// The line a piece's stitches run along, for a piece of half size `half`,
// corners `r` (no more than its half size), its stitches `inset` in from
// its edge: half its size, and its corners.
fn stitch_line(half: vec2<f32>, r: f32, inset: f32) -> vec3<f32> {
    let rr = min(r, min(half.x, half.y));
    return vec3<f32>(max(half - vec2<f32>(inset), vec2<f32>(1.0)), max(rr - inset, 1.0));
}

// A running stitch along a rounded box's edge (half size `hh`, corners
// `rr`, its outline out by `wob`) at `rel` (from its middle), `scale`
// pixels a point: (how much thread covers it, how high the thread is
// there 0 to 1, how much of a hole is there, the thread's twist).
fn stitch(rel: vec2<f32>, hh: vec2<f32>, rr: f32, wob: f32, scale: f32) -> vec4<f32> {
    return stitch_at(round_box(rel, hh, rr) + wob, perimeter(rel, hh, rr), scale);
}

// A running stitch along a line, at `din` from it (signed), `per.x` along
// it of its whole length `per.y` (a closed line's: its stitches fitted to
// a whole number), `scale` pixels a point: as `stitch`. Every stitch's, a
// plate's edge and a stage bit's outline or midrib
// (`stage/shapes/bits.wgsl`).
fn stitch_at(din: f32, per: vec2<f32>, scale: f32) -> vec4<f32> {
    let want = 7.0 * scale;
    let n = max(round(per.y / want), 1.0);
    let period = per.y / n;
    let dash = period * 0.58;
    let w = THREAD_HALF * scale;
    let along = (fract(per.x / period) - 0.5) * period;
    let cap = length(vec2<f32>(max(abs(along) - (dash * 0.5 - w), 0.0), din)) - w;
    let raised = clamp(-cap / w, 0.0, 1.0);
    let thread = clamp(THREAD_SOFT - cap, 0.0, 1.0);
    let hole = (1.0 - smoothstep(0.0, 1.2 * scale, length(vec2<f32>(abs(along) - dash * 0.5, din)))) * (1.0 - thread);
    let twist = 0.85 + 0.15 * sin((along + din) * 2.2 / scale);
    return vec4<f32>(thread, raised, hole, twist);
}

// The light from the upper left on a surface of normal `n`: (how bright,
// 1 on a flat face, and the matte sheen's highlight).
fn light(n: vec3<f32>, spec: f32, shin: f32) -> vec2<f32> {
    let l = normalize(vec3<f32>(-0.42, -0.62, 0.66));
    let k = 0.42 + 0.58 * clamp(dot(n, l) / l.z, 0.0, 1.6);
    let hv = normalize(l + vec3<f32>(0.0, 0.0, 1.0));
    // Held off 0: Metal's fast pow(0, y) goes through log2(0).
    let sp = pow(max(dot(n, hv), 1e-4), shin) * spec;
    return vec2<f32>(k, sp);
}

// A surface lit as `lit`, giving off light from within (`emit`, 0 to 1:
// a clay LED on): its colour `albedo` shining through it, brightest on
// its dome (`dome`, 0 at its foot to 1 at its top).
fn lamp(lit: vec3<f32>, albedo: vec3<f32>, emit: f32, dome: f32) -> vec3<f32> {
    let e = clamp(emit, 0.0, 1.0);
    let through = albedo * (0.75 + 0.6 * clamp(dome, 0.0, 1.0));
    return mix(lit, through, e);
}

// A piece's body at `rel` (from its middle; half size `half`, corners
// `r`, `scale` pixels a point): how far outside its outline (wobbling by
// `hand.x` where hand-made), how high it stands there without its swatch
// (`height` at its top: felt's soft bevel, clay's rolled edge `hand.y`
// wide, a thumb's dent `hand.z` deep; sunk under 0, a shallow bevel), and
// the wobble.
fn plate_body(rel: vec2<f32>, half: vec2<f32>, r: f32, seed: u32, hand: vec4<f32>, height: f32, felt: bool, scale: f32) -> vec3<f32> {
    var wob = 0.0;
    if hand.x > 0.0 {
        wob = wobble(rel / max(half, vec2<f32>(1.0)), seed, hand.x);
    }
    let d = round_box(rel, half, r) + wob;
    var bevel = 5.0 * scale;
    if !felt {
        bevel = min(min(half.x, half.y) * 0.95, 14.0 * scale);
    }
    if height < 0.0 {
        bevel = min(min(half.x, half.y), 4.0 * scale);
    }
    var h = height * profile(-d, bevel, hand.y);
    if hand.z > 0.0 {
        h = h - hand.z * dent(rel, half, h4(vec2<i32>(i32(seed), 11), 2u), scale);
    }
    return vec3<f32>(d, h, wob);
}

// Felt's fuzzy edge at `d` outside its outline, its fibres `fibre_h` high
// there (0 to 1) and `fibre` of them standing: how much the felt covers,
// and how much of a stray fibre lies just outside it.
fn plate_fuzzy(d: f32, fibre_h: f32, fibre: f32, fuzz: f32, scale: f32) -> vec2<f32> {
    let dd = d - (fibre_h - 0.45) * 1.6 * scale * fuzz;
    let cover = clamp(0.5 - dd, 0.0, 1.0);
    let reach = max(2.2 * scale * fuzz, 1e-3);
    let stray = fibre * (1.0 - smoothstep(0.0, reach, d)) * step(0.0, dd) * 0.85 * fuzz;
    return vec2<f32>(cover, stray);
}

// The shade a piece casts at `rel` (its half size `half`, corners `r`):
// soft, `blur` wide and `drop` down, and tight at its foot as it stands
// `lift` high; how dark (before how much of the piece shows), `dark` at
// most.
fn plate_cast(rel: vec2<f32>, half: vec2<f32>, r: f32, blur: f32, drop: f32, lift: f32, dark: f32, scale: f32) -> f32 {
    let off = vec2<f32>(0.0, drop);
    return cast_shade(round_box(rel - off, half, r), round_box(rel - off * 0.25, half, r), blur, lift, dark, scale);
}

// The shade a piece casts, from how far outside it a point is with the
// shade dropped all the way (`soft_d`) and a quarter of the way
// (`tight_d`): soft, `blur` wide, and tight at its foot as it stands
// `lift` high; how dark, `dark` at most. Every piece's, a plate's
// ([`plate_cast`]) and a word's string of dough (`dough.wgsl`).
fn cast_shade(soft_d: f32, tight_d: f32, blur: f32, lift: f32, dark: f32, scale: f32) -> f32 {
    let b = max(blur, 0.5);
    let soft = 1.0 - smoothstep(-b, b, soft_d);
    let tight = (1.0 - smoothstep(-0.5 * scale, 2.0 * scale, tight_d)) * clamp(max(lift, 0.0) / (2.0 * scale), 0.0, 1.0);
    return clamp(soft * dark + tight * 0.35 * min(dark * 2.0, 1.0), 0.0, 0.9);
}

// How much of a glow lies at `d` outside a piece that covers `cover` there.
fn plate_glowing(d: f32, cover: f32, scale: f32) -> f32 {
    return (1.0 - smoothstep(0.0, 10.0 * scale, max(d, 0.0))) * (1.0 - cover) * 0.6;
}

// A surface of `albedo` facing `n` in the warm light from the upper left:
// matte (`spec`, `shin`), its fibres or prints catching it at a slant
// (`sheen`).
fn plate_shine(albedo: vec3<f32>, n: vec3<f32>, spec: f32, shin: f32, sheen: f32) -> vec3<f32> {
    let lit = light(n, spec, shin);
    let warm = vec3<f32>(1.0, 0.95, 0.86);
    let rim = sheen * (1.0 - n.z) * 0.6;
    return albedo * lit.x * warm + vec3<f32>(lit.y) * warm + albedo * rim;
}

// Linear light as sRGB.
fn plate_encode(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(1e-6)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}