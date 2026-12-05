// The stage's bits (`stage/shapes/bits.rs`): pieces of the menus' felt and
// matte clay cut to a shape of their own (a rounded box, a star, a leaf, a
// teardrop) and turned, for the themes' sprites. The material is the
// plates' own (`surface_made`, `plate/surface.wgsl`); only the outline,
// where its stitches run and the shade it casts come from the shape. A
// bit's instance is a felt or clay piece's (`made_piece`) with its turn in
// `uv.z` (no thumb's dent) and its outline's code over its seed
// (`params.w`: seed + 65536 × code), its outline's own number in
// `params.y` (a box's corners, a star's points and inner corners).

const BIT_BOX: u32 = 0u;
const BIT_STAR: u32 = 1u;
const BIT_LEAF: u32 = 2u;
const BIT_DROP: u32 = 3u;

// How far `p` is outside a star pointing up, its points `r` from its
// middle, `n` of them, its inner corners `inner` of the way out.
fn bit_star(p: vec2<f32>, r: f32, n: f32, inner: f32) -> f32 {
    let an = 3.14159265 / n;
    let th = angle(p.x, -p.y);
    let bn = th - 2.0 * an * floor((th + an) / (2.0 * an));
    let q = length(p) * vec2<f32>(cos(bn), abs(sin(bn)));
    let tip = vec2<f32>(r, 0.0);
    let e = vec2<f32>(cos(an), sin(an)) * (r * inner) - tip;
    let w = q - tip;
    let t = clamp(dot(w, e) / dot(e, e), 0.0, 1.0);
    let d = length(w - e * t);
    return select(d, -d, e.x * w.y - e.y * w.x > 0.0);
}

// How far `p` is outside a leaf (two arcs meeting in points at its ends)
// along y, `half` its half width and half length.
fn bit_leaf(p: vec2<f32>, half: vec2<f32>) -> f32 {
    let w = max(half.x, 0.5);
    let h = max(half.y, w);
    let r = (h * h + w * w) / (2.0 * w);
    let d = r - w;
    let q = abs(p);
    if (q.y - h) * d > q.x * h {
        return length(q - vec2<f32>(0.0, h));
    }
    return length(q + vec2<f32>(d, 0.0)) - r;
}

// How far `p` is outside a teardrop: round at the bottom, `half` its half
// width and half height, coming to a rounded point `tip` across at the top.
fn bit_drop(p: vec2<f32>, half: vec2<f32>, tip: f32) -> f32 {
    let r1 = min(half.x, half.y);
    let r2 = min(tip, r1 * 0.9);
    let h = max(2.0 * half.y - r1 - r2, 1e-3);
    // From the round end's middle, the point upwards (+y here).
    let q = vec2<f32>(abs(p.x), (half.y - r1) - p.y);
    let b = (r1 - r2) / h;
    let a = sqrt(max(1.0 - b * b, 0.0));
    let k = dot(q, vec2<f32>(-b, a));
    if k < 0.0 {
        return length(q) - r1;
    }
    if k > a * h {
        return length(q - vec2<f32>(0.0, h)) - r2;
    }
    return dot(q, vec2<f32>(a, b)) - r1;
}

// How far `p` (from its middle, unturned) is outside a bit `half` its
// size, its outline `outline` with its own number `form`.
fn bit_outline(p: vec2<f32>, half: vec2<f32>, outline: u32, form: f32) -> f32 {
    if outline == BIT_STAR {
        let n = max(floor(form), 3.0);
        let inner = clamp(form - n, 0.1, 0.95);
        let r = min(half.x, half.y);
        let round = r * 0.1;
        return bit_star(p, r - round, n, inner) - round;
    }
    if outline == BIT_LEAF {
        let round = min(half.x, half.y) * 0.12;
        return bit_leaf(p, half - vec2<f32>(round)) - round;
    }
    if outline == BIT_DROP {
        return bit_drop(p, half, min(half.x, half.y) * 0.18);
    }
    return round_box(p, half, min(form, min(half.x, half.y)));
}

// `v` turned by `-turn` (the frame's pixels into the bit's own).
fn bit_turned(v: vec2<f32>, turn: f32) -> vec2<f32> {
    let c = cos(turn);
    let s = sin(turn);
    return vec2<f32>(c * v.x + s * v.y, -s * v.x + c * v.y);
}

// Bit `pc` (its outline `outline`, `form`, turned `turn`) at `p`.
fn bit_surface(pc: PieceIn, p: vec2<f32>, outline: u32, form: f32, turn: f32) -> Surf {
    let scale = pc.scale;
    let felt = pc.kind == PLATE_FELT;
    let rel = bit_turned(p - pc.c, turn);
    let q = (rel + pc.half) / scale;
    var wob = 0.0;
    if pc.hand.x > 0.0 {
        wob = wobble(rel / max(pc.half, vec2<f32>(1.0)), pc.seed, pc.hand.x);
    }
    let d = bit_outline(rel, pc.half, outline, form) + wob;
    // Its bevel within what its outline holds (a star's arms, a leaf's
    // width).
    var room = min(pc.half.x, pc.half.y);
    if outline == BIT_STAR {
        room = room * clamp(form - floor(form), 0.1, 0.95);
    }
    var bevel = 5.0 * scale;
    if !felt {
        bevel = min(room * 0.95, 14.0 * scale);
    }
    if pc.height < 0.0 {
        bevel = min(room, 4.0 * scale);
    }
    let h = pc.height * profile(-d, bevel, pc.hand.y);
    var st = vec4<f32>(0.0);
    if pc.thread.a > 0.0 {
        if outline == BIT_LEAF {
            // A leaf's vein: a running stitch down its middle.
            let span = pc.half.y * 0.78;
            let off = max(abs(rel.y) - span, 0.0);
            st = stitch_at(length(vec2<f32>(rel.x, off)), vec2<f32>(rel.y + span, 2.0 * span), scale);
        } else {
            let rho = sqrt(pc.half.x * pc.half.y);
            let along = (angle(rel.y, rel.x) + 3.14159265) * rho;
            st = stitch_at(d + pc.hand.w, vec2<f32>(along, 6.2831853 * rho), scale);
        }
    }
    var shaded = 0.0;
    if pc.height >= 0.0 && pc.shade.a > 0.0 {
        let off = vec2<f32>(0.0, pc.drop);
        let soft = bit_outline(bit_turned(p - pc.c - off, turn), pc.half, outline, form);
        let tight = bit_outline(bit_turned(p - pc.c - off * 0.25, turn), pc.half, outline, form);
        shaded = cast_shade(soft, tight, pc.blur, pc.height, pc.shade.a, scale);
    }
    return surface_made(pc, q, vec3<f32>(d, h, wob), st, shaded);
}

// A bit of felt (`felt`) or matte clay at `p`.
fn made_bit(o: Out, p: vec2<f32>, felt: bool) -> vec4<f32> {
    var pc = made_piece(o, felt);
    let coded = u32(o.params.w + 0.5);
    pc.seed = coded % 65536u;
    // No thumb's dent: its lane holds the turn (the whole vector set, as
    // Metal wants it).
    pc.hand = vec4<f32>(pc.hand.x, pc.hand.y, 0.0, pc.hand.w);
    let outline = coded / 65536u;
    let form = o.params.y;
    let turn = o.uv.z;
    // Nothing past its shade's and its glow's reach (a turned bit's quad
    // is mostly air at its corners).
    let reach = max(max(2.0 * pc.blur + abs(pc.drop), 2.2 * pc.scale * pc.fuzz), select(0.0, 10.0 * pc.scale, pc.glow.a > 0.0)) + 3.0 * pc.scale + pc.hand.x * 2.0;
    if bit_outline(bit_turned(p - pc.c, turn), pc.half, outline, form) > reach {
        return vec4<f32>(0.0);
    }
    let s0 = bit_surface(pc, p, outline, form, turn);
    if s0.alpha <= 0.0 {
        // Its shade and glow alone: no face to light.
        return surface_out(vec3<f32>(0.0), 0.0, s0.under, s0.add, screen.srgb > 0.5);
    }
    let sx = bit_surface(pc, p + vec2<f32>(1.0, 0.0), outline, form, turn);
    let sy = bit_surface(pc, p + vec2<f32>(0.0, 1.0), outline, form, turn);
    let n = normalize(vec3<f32>(s0.h - sx.h, s0.h - sy.h, 1.0));
    return surface_colour(pc, s0, n, screen.srgb > 0.5);
}
